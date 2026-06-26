#!/usr/bin/env python3
"""
loss.py
=======
Symmetric InfoNCE (contrastive) loss for two-tower metric learning.

SETUP (must match data_loader.py + model.py)
  Per batch of N, the model produces two L2-normalized embedding sets:
      query_emb  [N, D]   (degraded query: corrupted image + partial tags)
      source_emb [N, D]   (clean source:  full image + full tags)
  query_emb[i]'s positive is source_emb[i] (the diagonal). Every other source in
  the batch is an in-batch negative -> these are the hard, naturally-occurring 2D
  look-alikes that replace the trivial 3D distractors.

WHY THE MASK MATTERS
  With 5 queries per source, a batch can contain two queries from the SAME source.
  Then source_emb[a] and source_emb[b] are the same image -> source_emb[b] is a
  TRUE positive for query[a], not a negative. Treating it as a negative ("false
  negative") teaches the model to push apart things that should match and silently
  caps accuracy. We mask all off-diagonal entries with matching source_id to -inf.

TEMPERATURE
  Fixed at 0.07 by default (standard for InfoNCE). Deliberately NOT learnable so
  the training optimizer only ever needs model.parameters(). Set
  learnable_temperature=True to use a CLIP-style learnable log-scale -- if you do,
  you MUST add loss.parameters() to the optimizer.

RETURNS
  (loss, metrics) where metrics has: loss, acc (in-batch top-1), pos_sim, neg_sim.
  acc/pos_sim/neg_sim are cheap proxies you can log every step to watch learning
  without running full Recall@K eval.

REQUIRES
  torch
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class InfoNCELoss(nn.Module):
    def __init__(self, temperature: float = 0.07, learnable_temperature: bool = False):
        super().__init__()
        self.learnable = learnable_temperature
        if learnable_temperature:
            # CLIP-style: optimize a log scale, clamp to avoid runaway.
            self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / temperature)))
        else:
            self.register_buffer("inv_temp", torch.tensor(1.0 / temperature))

    def _scale(self) -> torch.Tensor:
        if self.learnable:
            return self.logit_scale.clamp(max=math.log(100.0)).exp()
        return self.inv_temp

    def forward(
        self,
        query_emb: torch.Tensor,     # [N, D], L2-normalized
        source_emb: torch.Tensor,    # [N, D], L2-normalized
        source_id: torch.Tensor,     # [N] long
    ):
        n = query_emb.size(0)
        device = query_emb.device

        # raw cosine similarity (embeddings are already unit-norm)
        sim = query_emb @ source_emb.t()                 # [N, N]
        logits = sim * self._scale()

        # ---- mask same-source off-diagonal entries (false negatives) -------- #
        sid = source_id.view(-1, 1)
        same = sid.eq(sid.t())                           # [N, N] True where same source
        eye = torch.eye(n, dtype=torch.bool, device=device)
        false_neg = same & ~eye                          # off-diagonal same-source
        logits = logits.masked_fill(false_neg, float("-inf"))

        targets = torch.arange(n, device=device)
        # `same` is symmetric, so logits.t() carries the same mask -> symmetric loss is safe.
        loss_q2s = F.cross_entropy(logits, targets)
        loss_s2q = F.cross_entropy(logits.t(), targets)
        loss = 0.5 * (loss_q2s + loss_s2q)

        # ---- diagnostics (no grad) ----------------------------------------- #
        with torch.no_grad():
            acc = (logits.argmax(dim=1) == targets).float().mean()
            pos_sim = sim.diag().mean()
            # mean over VALID negatives only (exclude diagonal + masked false negs)
            neg_mask = ~(eye | false_neg)
            neg_sim = sim[neg_mask].mean() if neg_mask.any() else torch.tensor(0.0, device=device)
            metrics = {
                "loss": loss.detach(),
                "acc": acc,                  # in-batch top-1 retrieval accuracy
                "pos_sim": pos_sim,          # mean cosine of true pairs (-> should rise)
                "neg_sim": neg_sim,          # mean cosine of negatives  (-> should fall)
            }
        return loss, metrics


# convenience functional form
def info_nce(query_emb, source_emb, source_id, temperature: float = 0.07):
    return InfoNCELoss(temperature=temperature)(query_emb, source_emb, source_id)


# --------------------------------------------------------------------------- #
# Smoke test:  python loss.py
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    torch.manual_seed(0)
    N, D = 8, 16

    def norm(x):
        return F.normalize(x, dim=1)

    crit = InfoNCELoss(temperature=0.07)

    # 1) random embeddings -> loss should be near ln(N) (chance level), low acc
    q = norm(torch.randn(N, D)); s = norm(torch.randn(N, D))
    sid = torch.arange(N)                       # all distinct sources
    loss, m = crit(q, s, sid)
    print(f"[random]   loss={m['loss']:.3f} (~ln N={math.log(N):.3f})  acc={m['acc']:.2f}")

    # 2) aligned embeddings (query==source) -> loss ~0, acc 1.0
    base = norm(torch.randn(N, D))
    loss, m = crit(base, base, sid)
    print(f"[aligned]  loss={m['loss']:.3f}  acc={m['acc']:.2f}  pos_sim={m['pos_sim']:.2f}")

    # 3) false-negative masking: items 0 and 1 share a source
    sid2 = torch.tensor([5, 5, 2, 3, 4, 6, 7, 8])
    q2 = base.clone(); s2 = base.clone()
    s2[1] = s2[0]                               # source 1 == source 0 (same image)
    loss_masked, mm = crit(q2, s2, sid2)
    # without masking, query0 would be wrongly punished for matching source1
    sid_nomask = torch.arange(N)
    loss_nomask, mn = crit(q2, s2, sid_nomask)
    print(f"[mask on ] loss={mm['loss']:.3f}  acc={mm['acc']:.2f}")
    print(f"[mask off] loss={mn['loss']:.3f}  acc={mn['acc']:.2f}  (should be WORSE)")
    print("masking helps:", float(mm["loss"]) < float(mn["loss"]))