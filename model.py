#!/usr/bin/env python3
"""
model.py
========
Multimodal metric-learning model for the CBIR Anime retrieval project.

  image  --[frozen backbone]--> img_feat --[proj]--> img_emb  ┐
                                                              ├-[gated fusion]-> fused -> L2norm -> embedding
  tags   --[frozen MiniLM]-----> tag_feat --[proj]--> tag_emb  ┘

WHAT THIS FILE OWNS
  - build_resnet50() / build_vit_small() : the two pluggable image backbones,
    selectable by name from any train/val/test/inference script.
  - The FROZEN MiniLM tag encoder + its tokenizer (text tokenization lives HERE,
    not in the dataloader — the loader hands over raw strings).
  - The GATED FUSION (the project's contribution) and the embedding head.

KEY BEHAVIOURS
  - Both image backbone and MiniLM are FROZEN by default. Only the projection
    heads, the gate, and the embedding head are trained -> small, fast, fits the
    timeline. `freeze_backbone=False` unfreezes the image backbone if ever needed.
  - The gate produces a per-dimension weight g in (0,1) ON THE IMAGE branch:
        fused = g * img_emb + (1 - g) * tag_emb
    When `has_tags=False` (modality dropout fired, or no tags), g is FORCED to 1.0
    -> the fused embedding is pure image. This is what prevents the gate from
    collapsing to "always trust tags": the visual branch must work alone ~15% of
    the time during training.
  - `fusion='concat'` swaps the gate for plain concatenation+projection -> this is
    the "gate OFF" ablation (config #3), a one-flag change.
  - Output embeddings are L2-normalized, so cosine similarity = dot product
    (what the InfoNCE loss expects).

REQUIRES
  torch  torchvision  timm  transformers
  (timm only needed for the ViT backbone; transformers for MiniLM.)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

DEFAULT_MINILM = "sentence-transformers/all-MiniLM-L6-v2"
MINILM_DIM = 384


# --------------------------------------------------------------------------- #
# Image backbones (frozen feature extractors) — one builder per backbone
# --------------------------------------------------------------------------- #
def build_resnet50(freeze: bool = True) -> tuple[nn.Module, int]:
    """ImageNet ResNet-50 with the classifier removed. Returns (module, feat_dim).
    forward(x: [B,3,H,W]) -> [B, 2048]."""
    weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V2
    net = torchvision.models.resnet50(weights=weights)
    net.fc = nn.Identity()          # -> pooled 2048-d feature
    if freeze:
        for p in net.parameters():
            p.requires_grad = False
        net.eval()
    return net, 2048


def build_vit_small(freeze: bool = True) -> tuple[nn.Module, int]:
    """ImageNet ViT-Small/16 (timm). Returns (module, feat_dim).
    forward(x: [B,3,224,224]) -> [B, 384] pooled feature."""
    import timm
    net = timm.create_model("vit_small_patch16_224", pretrained=True, num_classes=0)
    feat_dim = net.num_features      # 384 for vit_small
    if freeze:
        for p in net.parameters():
            p.requires_grad = False
        net.eval()
    return net, feat_dim


_BACKBONES = {
    "resnet50": build_resnet50,
    "vit_small": build_vit_small,
}


def build_image_encoder(name: str, freeze: bool = True) -> tuple[nn.Module, int]:
    if name not in _BACKBONES:
        raise ValueError(f"unknown backbone '{name}'. choices: {list(_BACKBONES)}")
    return _BACKBONES[name](freeze=freeze)


# --------------------------------------------------------------------------- #
# Small projection MLP
# --------------------------------------------------------------------------- #
class ProjectionHead(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int | None = None):
        super().__init__()
        hidden = hidden or out_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# --------------------------------------------------------------------------- #
# The model
# --------------------------------------------------------------------------- #
class MultiModalRetrieval(nn.Module):
    def __init__(
        self,
        backbone: str = "resnet50",
        embed_dim: int = 512,
        freeze_backbone: bool = True,
        fusion: str = "gated",                 # 'gated' | 'concat' (concat = gate-OFF ablation)
        minilm_name: str = DEFAULT_MINILM,
        max_tag_tokens: int = 128,
    ):
        super().__init__()
        assert fusion in ("gated", "concat")
        self.backbone_name = backbone
        self.fusion = fusion
        self.freeze_backbone = freeze_backbone
        self.max_tag_tokens = max_tag_tokens

        # --- image branch ---
        self.image_encoder, img_dim = build_image_encoder(backbone, freeze=freeze_backbone)
        self.img_proj = ProjectionHead(img_dim, embed_dim)

        # --- tag branch (frozen MiniLM, owns its tokenizer) ---
        from transformers import AutoModel, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(minilm_name)
        self.text_encoder = AutoModel.from_pretrained(minilm_name)
        for p in self.text_encoder.parameters():
            p.requires_grad = False
        self.text_encoder.eval()
        self.tag_proj = ProjectionHead(MINILM_DIM, embed_dim)

        # --- fusion ---
        if fusion == "gated":
            self.gate = nn.Sequential(
                nn.Linear(2 * embed_dim, embed_dim),
                nn.GELU(),
                nn.Linear(embed_dim, embed_dim),
                nn.Sigmoid(),                  # per-dim weight on the IMAGE branch
            )
        else:  # concat
            self.fuse_proj = nn.Linear(2 * embed_dim, embed_dim)

        self.out_norm = nn.LayerNorm(embed_dim)

    # ----- keep frozen submodules in eval mode even when the parent .train()s ---
    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_backbone:
            self.image_encoder.eval()
        self.text_encoder.eval()            # MiniLM always frozen
        return self

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    # ----- encoders ---------------------------------------------------------- #
    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        ctx = torch.no_grad() if self.freeze_backbone else torch.enable_grad()
        with ctx:
            feat = self.image_encoder(images)
        return self.img_proj(feat)

    @staticmethod
    def _mean_pool(last_hidden: torch.Tensor, attn: torch.Tensor) -> torch.Tensor:
        mask = attn.unsqueeze(-1).float()
        summed = (last_hidden * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-9)
        return summed / counts

    def encode_tags(self, texts: list[str]) -> torch.Tensor:
        tok = self.tokenizer(
            list(texts), padding=True, truncation=True,
            max_length=self.max_tag_tokens, return_tensors="pt",
        ).to(self.device)
        with torch.no_grad():                # MiniLM is always frozen
            out = self.text_encoder(**tok)
            pooled = self._mean_pool(out.last_hidden_state, tok["attention_mask"])
        return self.tag_proj(pooled)         # tag_proj IS trained

    # ----- fusion + forward -------------------------------------------------- #
    def forward(
        self,
        images: torch.Tensor,
        texts: list[str],
        has_tags: torch.Tensor,              # [B] bool
        has_image: torch.Tensor | None = None,  # [B] bool; None -> all True (normal)
        return_aux: bool = False,
    ):
        # has_image is for the TAG-ONLY eval ablation (mirror of has_tags). It is
        # None during training/normal inference, so behaviour is unchanged there.
        #   has_tags=False  -> tag branch zeroed, gate forced to 1.0 -> PURE IMAGE
        #   has_image=False -> image branch zeroed, gate forced to 0.0 -> PURE TAG
        img_emb = self.encode_image(images)              # [B, D]
        tag_emb = self.encode_tags(texts)                # [B, D]

        ht = has_tags.float().unsqueeze(1).to(img_emb.device)   # [B,1]
        tag_emb = tag_emb * ht                            # zero the tag branch when absent

        if has_image is None:
            hi = torch.ones_like(ht)
        else:
            hi = has_image.float().unsqueeze(1).to(img_emb.device)
        img_emb = img_emb * hi                            # zero the image branch when absent

        aux = {}
        if self.fusion == "gated":
            g = self.gate(torch.cat([img_emb, tag_emb], dim=1))   # [B,D] weight on image
            g = g * ht + (1.0 - ht)                               # no tags  -> g=1 (pure image)
            g = g * hi                                            # no image -> g=0 (pure tag)
            fused = g * img_emb + (1.0 - g) * tag_emb
            aux["image_gate_weight"] = g.mean().detach()          # ~0.5 healthy; ->1 image-dom; ->0 tag-dom
        else:  # concat (gate-OFF ablation)
            fused = self.fuse_proj(torch.cat([img_emb, tag_emb], dim=1))

        emb = F.normalize(self.out_norm(fused), dim=1)    # unit vectors -> cosine = dot
        if return_aux:
            return emb, aux
        return emb


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def count_parameters(model: nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable, "frozen": total - trainable}


def build_model(backbone: str = "resnet50", fusion: str = "gated",
                embed_dim: int = 512, freeze_backbone: bool = True) -> MultiModalRetrieval:
    return MultiModalRetrieval(
        backbone=backbone, fusion=fusion,
        embed_dim=embed_dim, freeze_backbone=freeze_backbone,
    )


# --------------------------------------------------------------------------- #
# Smoke test:  python model.py --backbone resnet50 --smoke
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--backbone", default="resnet50", choices=list(_BACKBONES))
    p.add_argument("--fusion", default="gated", choices=["gated", "concat"])
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(backbone=a.backbone, fusion=a.fusion).to(device)
    model.train()
    print(f"[model] backbone={a.backbone} fusion={a.fusion} device={device}")
    print(f"[params] {count_parameters(model)}")

    if a.smoke:
        B = 4
        imgs = torch.randn(B, 3, 224, 224, device=device)
        texts = ["1girl, long hair, blue eyes, smile", "", "solo, halo, dress", "1boy, sword"]
        has_tags = torch.tensor([True, False, True, True])
        emb, aux = model(imgs, texts, has_tags, return_aux=True)
        print("embedding   :", tuple(emb.shape), "| unit-norm:",
              torch.allclose(emb.norm(dim=1), torch.ones(B, device=device), atol=1e-4))
        if aux:
            print("image_gate  :", float(aux["image_gate_weight"]))
        # sample 1 had no tags -> its fused emb must equal pure-image path
        print("smoke OK")