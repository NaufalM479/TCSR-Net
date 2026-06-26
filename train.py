#!/usr/bin/env python3
"""
train.py
========
Training loop for the CBIR Anime multimodal retrieval model. Wires together
data_loader.py (data) + model.py (backbones + gated fusion) + loss.py (InfoNCE).

EXPERIMENT MATRIX  (every config is a flag combo — no code edits)
  #1 ResNet50 + gated   : --backbone resnet50 --fusion gated
  #2 ViT-small + gated   : --backbone vit_small --fusion gated
  #3 gate OFF (ablation) : --fusion concat
  #4 no modality dropout : --modality-dropout 0.0
  #5 in-batch negatives  : (default — hard-neg mining not enabled)

WHAT IT DOES
  - AMP (mixed precision) for speed on the RTX 5070 Ti.
  - AdamW on TRAINABLE params only (frozen backbone/MiniLM excluded automatically).
  - Cosine LR schedule with warmup.
  - train_set.set_epoch(e) every epoch  -> per-epoch tag corruption (else it freezes).
  - Logs train loss/acc/pos_sim/neg_sim AND the SOURCE-side gate weight every epoch
    (source always has full tags, so its gate is the honest collapse indicator:
     ~0.5 healthy, ->1 image-dominant, ->0 collapsed-to-tags).
  - Real retrieval eval on val (Recall@1/5/10 + mAP against the val gallery) every
    --eval-every epochs; saves a checkpoint each time + tracks best.pt by Recall@1.
  - Writes runs/<name>/log.csv  (one row per epoch -> your training-curve figures).

REQUIRES
  torch torchvision timm transformers pandas pillow  (+ the 4 project files alongside)
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from data_loader import LoaderConfig, build_dataloaders, build_gallery_loader
from model import build_model, count_parameters
from loss import InfoNCELoss


# --------------------------------------------------------------------------- #
# Retrieval evaluation (monitoring metric — full ISC2021 metrics live in eval.py)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def _encode_gallery(model, loader, device, amp):
    embs, ids = [], []
    for b in loader:
        with torch.autocast("cuda", enabled=amp):
            e = model(b["image"].to(device, non_blocking=True),
                      b["text"],
                      torch.ones(len(b["text"]), dtype=torch.bool))
        embs.append(e.float().cpu())
        ids.append(b["image_id"])
    return torch.cat(embs), torch.cat(ids)


@torch.no_grad()
def _encode_queries(model, loader, device, amp):
    embs, targets = [], []
    for b in loader:
        with torch.autocast("cuda", enabled=amp):
            e = model(b["query_image"].to(device, non_blocking=True),
                      b["query_text"],
                      b["query_has_tags"])
        embs.append(e.float().cpu())
        targets.append(b["source_id"])
    return torch.cat(embs), torch.cat(targets)


@torch.no_grad()
def retrieval_eval(model, val_loader, gallery_loader, device, amp) -> dict:
    """Recall@1/5/10 + mAP. One relevant gallery item per query (its source), so
    mAP here == mean reciprocal rank."""
    model.eval()
    g_emb, g_ids = _encode_gallery(model, gallery_loader, device, amp)
    q_emb, q_tgt = _encode_queries(model, val_loader, device, amp)

    id_to_idx = {int(i): k for k, i in enumerate(g_ids.tolist())}
    # map each query's source_id to its row in the gallery
    true_idx = torch.tensor([id_to_idx.get(int(t), -1) for t in q_tgt.tolist()])
    valid = true_idx >= 0
    q_emb, true_idx = q_emb[valid], true_idx[valid]

    g_emb_d = g_emb.to(device)
    ranks = []
    for s in range(0, q_emb.size(0), 1024):           # chunk to bound memory
        chunk = q_emb[s:s + 1024].to(device)
        sims = chunk @ g_emb_d.t()                    # [c, G]
        ti = true_idx[s:s + 1024].to(device)
        true_scores = sims.gather(1, ti.view(-1, 1))  # [c,1]
        r = (sims >= true_scores).sum(dim=1)          # rank of the true item (ties incl.)
        ranks.append(r.cpu())
    ranks = torch.cat(ranks).float()

    model.train()
    return {
        "recall@1": (ranks <= 1).float().mean().item(),
        "recall@5": (ranks <= 5).float().mean().item(),
        "recall@10": (ranks <= 10).float().mean().item(),
        "mAP": (1.0 / ranks).mean().item(),
        "n_query": int(ranks.numel()),
        "gallery_size": int(g_emb.size(0)),
    }


# --------------------------------------------------------------------------- #
# Train
# --------------------------------------------------------------------------- #
def train(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)

    run_dir = Path(args.out_dir) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "args.json").write_text(json.dumps(vars(args), indent=2))

    # ---- data ---- #
    cfg = LoaderConfig(
        data_root=args.data_root,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        tag_modality_dropout=args.modality_dropout,
        tag_drop_min=args.tag_drop_min,
        tag_drop_max=args.tag_drop_max,
        tag_inject_max=args.tag_inject_max,
    )
    loaders = build_dataloaders(cfg)
    train_loader, val_loader, train_set = loaders["train"], loaders["val"], loaders["train_set"]
    gallery_loader = build_gallery_loader(cfg, split="val", include_distractors=True)

    # ---- model + loss ---- #
    model = build_model(
        backbone=args.backbone, fusion=args.fusion,
        embed_dim=args.embed_dim, freeze_backbone=not args.unfreeze_backbone,
    ).to(device)
    model.train()
    criterion = InfoNCELoss(temperature=args.temperature).to(device)
    print(f"[model] {args.backbone} fusion={args.fusion} | params {count_parameters(model)}")

    # ---- optimizer + schedule (trainable params only) ---- #
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    total_steps = args.epochs * len(train_loader)
    try:
        from transformers import get_cosine_schedule_with_warmup
        warmup = int(args.warmup_ratio * total_steps)
        scheduler = get_cosine_schedule_with_warmup(optimizer, warmup, total_steps)
    except Exception:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, total_steps)

    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)

    # ---- log file ---- #
    log_path = run_dir / "log.csv"
    log_fields = ["epoch", "train_loss", "train_acc", "pos_sim", "neg_sim",
                  "gate_weight", "lr", "recall@1", "recall@5", "recall@10", "mAP",
                  "epoch_sec"]
    with open(log_path, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=log_fields).writeheader()

    best_r1 = -1.0
    ones_cache = None

    for epoch in range(args.epochs):
        train_set.set_epoch(epoch)            # <-- per-epoch corruption (critical)
        model.train()
        t0 = time.time()
        agg = {"loss": 0.0, "acc": 0.0, "pos": 0.0, "neg": 0.0, "gate": 0.0, "n": 0}

        for step, b in enumerate(train_loader):
            q_img = b["query_image"].to(device, non_blocking=True)
            s_img = b["source_image"].to(device, non_blocking=True)
            q_has = b["query_has_tags"]
            sid = b["source_id"].to(device, non_blocking=True)
            if ones_cache is None or ones_cache.numel() != q_has.numel():
                ones_cache = torch.ones(q_has.numel(), dtype=torch.bool)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=args.amp):
                q_emb = model(q_img, b["query_text"], q_has)
                s_emb, s_aux = model(s_img, b["source_text"], ones_cache, return_aux=True)
                loss, m = criterion(q_emb, s_emb, sid)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            bs = q_img.size(0)
            agg["loss"] += m["loss"].item() * bs
            agg["acc"] += m["acc"].item() * bs
            agg["pos"] += m["pos_sim"].item() * bs
            agg["neg"] += m["neg_sim"].item() * bs
            agg["gate"] += float(s_aux.get("image_gate_weight", float("nan"))) * bs
            agg["n"] += bs

            if step % args.log_every == 0:
                print(f"  e{epoch} s{step}/{len(train_loader)} "
                      f"loss={m['loss']:.3f} acc={m['acc']:.3f} "
                      f"gate={float(s_aux.get('image_gate_weight', float('nan'))):.3f} "
                      f"lr={scheduler.get_last_lr()[0]:.2e}")

        n = max(agg["n"], 1)
        row = {
            "epoch": epoch,
            "train_loss": agg["loss"] / n,
            "train_acc": agg["acc"] / n,
            "pos_sim": agg["pos"] / n,
            "neg_sim": agg["neg"] / n,
            "gate_weight": agg["gate"] / n,
            "lr": scheduler.get_last_lr()[0],
            "recall@1": "", "recall@5": "", "recall@10": "", "mAP": "",
            "epoch_sec": round(time.time() - t0, 1),
        }

        # ---- periodic real eval + checkpoint ---- #
        do_eval = ((epoch + 1) % args.eval_every == 0) or (epoch + 1 == args.epochs)
        if do_eval:
            ev = retrieval_eval(model, val_loader, gallery_loader, device, args.amp)
            row.update({k: round(ev[k], 4) for k in ("recall@1", "recall@5", "recall@10", "mAP")})
            print(f"[eval e{epoch}] R@1={ev['recall@1']:.4f} R@5={ev['recall@5']:.4f} "
                  f"R@10={ev['recall@10']:.4f} mAP={ev['mAP']:.4f} "
                  f"(Q={ev['n_query']} G={ev['gallery_size']})")

            ckpt = {
                "epoch": epoch, "args": vars(args), "model": model.state_dict(),
                "optimizer": optimizer.state_dict(), "metrics": ev,
            }
            torch.save(ckpt, run_dir / f"ckpt_epoch{epoch+1}.pt")
            if ev["recall@1"] > best_r1:
                best_r1 = ev["recall@1"]
                torch.save(ckpt, run_dir / "best.pt")
                print(f"  -> new best R@1={best_r1:.4f} (saved best.pt)")

        with open(log_path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=log_fields).writerow(row)
        print(f"[epoch {epoch}] loss={row['train_loss']:.3f} acc={row['train_acc']:.3f} "
              f"gate={row['gate_weight']:.3f} ({row['epoch_sec']}s)")

    torch.save({"epoch": args.epochs - 1, "args": vars(args),
                "model": model.state_dict()}, run_dir / "last.pt")
    print(f"[done] best val R@1={best_r1:.4f} | logs+ckpts in {run_dir}")


# --------------------------------------------------------------------------- #
def parse_args():
    p = argparse.ArgumentParser(description="Train CBIR Anime multimodal retrieval")
    p.add_argument("--data-root", required=True)
    p.add_argument("--run-name", default=None)
    p.add_argument("--out-dir", default="./runs")

    # model
    p.add_argument("--backbone", default="resnet50", choices=["resnet50", "vit_small"])
    p.add_argument("--fusion", default="gated", choices=["gated", "concat"])
    p.add_argument("--embed-dim", type=int, default=512)
    p.add_argument("--unfreeze-backbone", action="store_true",
                   help="train the image backbone too (default: frozen)")

    # data / corruption
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--modality-dropout", type=float, default=0.15,
                   help="prob of dropping ALL query tags (set 0.0 for ablation #4)")
    p.add_argument("--tag-drop-min", type=float, default=0.4)
    p.add_argument("--tag-drop-max", type=float, default=0.6)
    p.add_argument("--tag-inject-max", type=int, default=0)

    # optim
    p.add_argument("--epochs", type=int, default=35)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--temperature", type=float, default=0.07)

    # runtime
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--amp", action="store_true", default=True)
    p.add_argument("--no-amp", dest="amp", action="store_false")

    args = p.parse_args()
    if args.run_name is None:
        args.run_name = f"{args.backbone}_{args.fusion}"
        if args.unfreeze_backbone:
            args.run_name += "_unfrozen"
        if args.modality_dropout == 0.0:
            args.run_name += "_nodrop"
    return args


if __name__ == "__main__":
    train(parse_args())