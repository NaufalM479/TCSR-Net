#!/usr/bin/env python3
"""
data_loader.py
==============
Datasets + dataloaders for the CBIR Anime near-duplicate retrieval project.

WHAT THIS FILE OWNS
  - QueryPairDataset : yields (query, its source) pairs for two-tower contrastive
                       training. Applies *query-side* tag corruption and tag-modality
                       dropout. The source side stays clean (canonical gallery entry).
  - GalleryDataset   : yields every gallery item (references + distractors) for a
                       split, for encoding the searchable index at eval time.
  - build_dataloaders: convenience builder returning train/val loaders.

DESIGN (read before editing)
  Two-tower / CLIP-style contrastive setup. Each item is a (query, source) PAIR.
  In a batch of N:
      query[i]'s positive  = source[i]      (the diagonal)
      query[i]'s negatives = source[j != i] (free in-batch negatives)
  -> This is what replaces the trivial 3D distractors with hard, naturally-occurring
     2D look-alikes. The InfoNCE loss (next file) computes an N x N similarity matrix,
     treats the diagonal as positives, and MUST mask off-diagonal entries whose
     source_id matches (two queries from the same source would otherwise be a
     "false negative"). That is why every item returns `source_id`.

  ASYMMETRIC CORRUPTION (the honesty of the task depends on this)
      query  = degraded user input : corrupted image (already on disk from
               data_pipeline.py) + PARTIAL tags (+ sometimes NO tags).
      source = clean canonical entry: full image + full tags.

  COLLAPSE PREVENTION
      tag corruption  : drop 40-60% of tags per query (realistic partial input).
      tag dropout     : with prob `tag_modality_dropout`, drop ALL query tags
                        (train only) -> forces the visual encoder to stay competent
                        so the gate cannot collapse to "always trust tags".
      (We deliberately never drop the IMAGE modality: that would *encourage* tag
       reliance, the opposite of the goal.)

  DETERMINISM
      train : corruption seed = f(query_id, epoch)  -> reproducible AND varies per
              epoch. Call dataset.set_epoch(e) at the start of every epoch.
      eval  : corruption seed = f(query_id)         -> frozen, so validation/test is
              stable across epochs and comparable across model configs.

  TAG TEXT
      Corruption operates on the raw tag LIST, then re-normalizes through the SAME
      normalize_tags_for_text() used by data_pipeline.py (imported here, not copied).

REQUIRES
  torch  torchvision  pandas  pillow   (and data_pipeline.py importable alongside)
"""

from __future__ import annotations

import random
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T

# Single source of truth for tag normalization (shared with the generator).
from data_pipeline import normalize_tags_for_text


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
@dataclass
class LoaderConfig:
    data_root: Path
    image_size: int = 224
    batch_size: int = 128
    num_workers: int = 8
    seed: int = 42

    # tag corruption (query side only)
    tag_drop_min: float = 0.4          # min fraction of tags to DROP
    tag_drop_max: float = 0.6          # max fraction of tags to DROP
    tag_inject_max: int = 0            # max random tags to inject (0 = off)
    tag_modality_dropout: float = 0.15  # prob of dropping ALL query tags (train only)

    mean: tuple = IMAGENET_MEAN
    std: tuple = IMAGENET_STD

    def __post_init__(self):
        self.data_root = Path(self.data_root)


# --------------------------------------------------------------------------- #
# Stable, salt-free seeding (so runs are reproducible across processes)
# --------------------------------------------------------------------------- #
def _stable_seed(*parts) -> int:
    s = "|".join(str(p) for p in parts)
    return zlib.crc32(s.encode("utf-8")) & 0xFFFFFFFF


# --------------------------------------------------------------------------- #
# Tag corruption
# --------------------------------------------------------------------------- #
class TagCorruptor:
    """
    Turns a clean tag LIST into a (possibly partial / empty) normalized text string,
    simulating imperfect user input. Pure-python + a passed-in RNG -> fully
    deterministic given the seed, and unit-testable without torch.
    """

    def __init__(self, cfg: LoaderConfig, vocab: list[str], train: bool):
        self.drop_min = cfg.tag_drop_min
        self.drop_max = cfg.tag_drop_max
        self.inject_max = cfg.tag_inject_max
        self.modality_dropout = cfg.tag_modality_dropout
        self.vocab = vocab
        self.train = train

    def __call__(self, tags: list[str], rng: random.Random) -> tuple[str, bool]:
        """Returns (normalized_text, has_tags)."""
        # 1. modality dropout (train only): drop the entire tag branch.
        if self.train and self.modality_dropout > 0 and rng.random() < self.modality_dropout:
            return "", False

        kept = list(tags)

        # 2. partial drop (realistic: user omits some tags).
        if kept:
            drop_frac = rng.uniform(self.drop_min, self.drop_max)
            n_keep = max(0, round(len(kept) * (1.0 - drop_frac)))
            kept = rng.sample(kept, n_keep) if n_keep < len(kept) else kept

        # 3. optional injection of unrelated tags (user adds wrong/extra tags).
        if self.inject_max > 0 and self.vocab:
            n_inj = rng.randint(0, self.inject_max)
            for _ in range(n_inj):
                kept.append(rng.choice(self.vocab))

        if not kept:
            return "", False
        rng.shuffle(kept)  # order shouldn't matter to the encoder; randomize anyway
        return normalize_tags_for_text(kept), True


# --------------------------------------------------------------------------- #
# Image transforms
# --------------------------------------------------------------------------- #
def build_image_transform(cfg: LoaderConfig, train: bool) -> T.Compose:
    resize = int(round(cfg.image_size * 1.15))
    if train:
        # Light spatial aug ON TOP of the corruption already baked into the query.
        return T.Compose([
            T.Resize(resize),
            T.RandomCrop(cfg.image_size),
            T.RandomHorizontalFlip(p=0.5),
            T.ToTensor(),
            T.Normalize(cfg.mean, cfg.std),
        ])
    # Deterministic: used for val/test queries AND for ALL source/gallery images,
    # so the query-side and gallery-side preprocessing match exactly.
    return T.Compose([
        T.Resize(resize),
        T.CenterCrop(cfg.image_size),
        T.ToTensor(),
        T.Normalize(cfg.mean, cfg.std),
    ])


def _load_rgb(path: Path) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGB")


# --------------------------------------------------------------------------- #
# QueryPairDataset  (training / validation)
# --------------------------------------------------------------------------- #
class QueryPairDataset(Dataset):
    """
    Reads mapping.csv, filters to one split, and yields (query, source) pairs.

    Item dict:
        query_image     : FloatTensor [3, H, W]   (corrupted-on-disk + light aug)
        source_image    : FloatTensor [3, H, W]   (clean canonical)
        query_text      : str   (partial/normalized tags; may be "")
        source_text     : str   (full/normalized tags)
        query_has_tags  : bool  (False if modality-dropped or empty)
        source_id       : int
        query_id        : str
    """

    def __init__(self, cfg: LoaderConfig, split: str, train: bool):
        self.cfg = cfg
        self.split = split
        self.train = train
        self.epoch = 0

        df = pd.read_csv(cfg.data_root / "annotations" / "mapping.csv")
        self.df = df[df["split"] == split].reset_index(drop=True)
        if len(self.df) == 0:
            raise ValueError(f"mapping.csv has no rows for split='{split}'")

        # injection vocab (only built/used if tag_inject_max > 0)
        vocab: list[str] = []
        if cfg.tag_inject_max > 0:
            seen = set()
            for raw in self.df["query_tags"].fillna(""):
                for t in str(raw).split():
                    if t not in seen:
                        seen.add(t)
                        vocab.append(t)
        self.corruptor = TagCorruptor(cfg, vocab, train=train)

        self.q_tf = build_image_transform(cfg, train=train)
        self.s_tf = build_image_transform(cfg, train=False)  # source always deterministic

    def set_epoch(self, epoch: int) -> None:
        """Call at the start of each TRAIN epoch so corruption varies but stays
        reproducible. No-op effect on eval splits (their seed ignores epoch)."""
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.df)

    def _corruption_rng(self, query_id: str) -> random.Random:
        if self.train:
            return random.Random(_stable_seed(self.cfg.seed, query_id, self.epoch))
        return random.Random(_stable_seed(self.cfg.seed, query_id))  # frozen for eval

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        try:
            q_img = self.q_tf(_load_rgb(self.cfg.data_root / row["query_path"]))
            s_img = self.s_tf(_load_rgb(self.cfg.data_root / row["source_path"]))
        except Exception as e:  # never let one bad file kill a long run
            print(f"[loader] skip unreadable pair ({row['query_id']}): {e}")
            return self.__getitem__((idx + 1) % len(self.df))

        raw_tags = str(row["query_tags"]).split() if pd.notna(row["query_tags"]) else []
        rng = self._corruption_rng(str(row["query_id"]))
        query_text, has_tags = self.corruptor(raw_tags, rng)

        # source text = the clean, full normalized tags (query inherited source tags,
        # so query_tags_text is exactly the source's canonical text).
        source_text = str(row["query_tags_text"]) if pd.notna(row["query_tags_text"]) else ""

        return {
            "query_image": q_img,
            "source_image": s_img,
            "query_text": query_text,
            "source_text": source_text,
            "query_has_tags": bool(has_tags),
            "source_id": int(row["source_id"]),
            "query_id": str(row["query_id"]),
        }


# --------------------------------------------------------------------------- #
# GalleryDataset  (evaluation / indexing)
# --------------------------------------------------------------------------- #
class GalleryDataset(Dataset):
    """
    Reads gallery.csv for one split and yields every searchable item
    (references + distractors). Clean images, full tags -> this is the index the
    queries are ranked against at eval time.

    Item dict:
        image        : FloatTensor [3, H, W]
        text         : str   (full normalized tags)
        image_id     : int
        is_distractor: bool
    """

    def __init__(self, cfg: LoaderConfig, split: str, include_distractors: bool = True):
        self.cfg = cfg
        df = pd.read_csv(cfg.data_root / "annotations" / "gallery.csv")
        df = df[df["split"] == split]
        if not include_distractors:
            df = df[df["is_distractor"] == 0]
        self.df = df.reset_index(drop=True)
        self.tf = build_image_transform(cfg, train=False)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        try:
            img = self.tf(_load_rgb(self.cfg.data_root / row["image_path"]))
        except Exception as e:
            print(f"[loader] skip unreadable gallery item ({row['image_id']}): {e}")
            return self.__getitem__((idx + 1) % len(self.df))
        text = str(row["tags_text"]) if pd.notna(row["tags_text"]) else ""
        return {
            "image": img,
            "text": text,
            "image_id": int(row["image_id"]),
            "is_distractor": bool(row["is_distractor"]),
        }


# --------------------------------------------------------------------------- #
# Collate functions  (keep text as a list of strings; the MODEL tokenizes/encodes)
# --------------------------------------------------------------------------- #
def collate_pairs(batch: list[dict]) -> dict:
    return {
        "query_image": torch.stack([b["query_image"] for b in batch]),
        "source_image": torch.stack([b["source_image"] for b in batch]),
        "query_text": [b["query_text"] for b in batch],
        "source_text": [b["source_text"] for b in batch],
        "query_has_tags": torch.tensor([b["query_has_tags"] for b in batch], dtype=torch.bool),
        "source_id": torch.tensor([b["source_id"] for b in batch], dtype=torch.long),
        "query_id": [b["query_id"] for b in batch],
    }


def collate_gallery(batch: list[dict]) -> dict:
    return {
        "image": torch.stack([b["image"] for b in batch]),
        "text": [b["text"] for b in batch],
        "image_id": torch.tensor([b["image_id"] for b in batch], dtype=torch.long),
        "is_distractor": torch.tensor([b["is_distractor"] for b in batch], dtype=torch.bool),
    }


def _worker_init_fn(worker_id: int) -> None:
    # Decent per-worker reproducibility for torchvision's RNG-driven augs.
    base = torch.initial_seed() % (2 ** 32)
    np.random.seed(base + worker_id)
    random.seed(base + worker_id)


# --------------------------------------------------------------------------- #
# Builders
# --------------------------------------------------------------------------- #
def build_dataloaders(cfg: LoaderConfig) -> dict:
    """Returns {'train': DataLoader, 'val': DataLoader, 'train_set': ds, 'val_set': ds}.
    Remember to call train_set.set_epoch(e) at the start of every epoch."""
    train_set = QueryPairDataset(cfg, split="train", train=True)
    val_set = QueryPairDataset(cfg, split="val", train=False)

    g = torch.Generator()
    g.manual_seed(cfg.seed)

    train_loader = DataLoader(
        train_set, batch_size=cfg.batch_size, shuffle=True,
        num_workers=cfg.num_workers, collate_fn=collate_pairs,
        pin_memory=True, drop_last=True,            # drop_last keeps the N x N matrix square
        worker_init_fn=_worker_init_fn, generator=g,
        persistent_workers=cfg.num_workers > 0,
    )
    val_loader = DataLoader(
        val_set, batch_size=cfg.batch_size, shuffle=False,
        num_workers=cfg.num_workers, collate_fn=collate_pairs,
        pin_memory=True, drop_last=False,
        worker_init_fn=_worker_init_fn,
        persistent_workers=cfg.num_workers > 0,
    )
    return {"train": train_loader, "val": val_loader,
            "train_set": train_set, "val_set": val_set}


def build_gallery_loader(cfg: LoaderConfig, split: str,
                         include_distractors: bool = True) -> DataLoader:
    ds = GalleryDataset(cfg, split=split, include_distractors=include_distractors)
    return DataLoader(
        ds, batch_size=cfg.batch_size, shuffle=False,
        num_workers=cfg.num_workers, collate_fn=collate_gallery,
        pin_memory=True, persistent_workers=cfg.num_workers > 0,
    )


# --------------------------------------------------------------------------- #
# Smoke test:  python data_loader.py --data-root ./data --smoke
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--smoke", action="store_true", help="load one batch and print shapes")
    a = p.parse_args()

    cfg = LoaderConfig(data_root=a.data_root, batch_size=a.batch_size,
                       num_workers=a.num_workers)
    loaders = build_dataloaders(cfg)
    loaders["train_set"].set_epoch(0)

    if a.smoke:
        batch = next(iter(loaders["train"]))
        print("query_image  :", tuple(batch["query_image"].shape))
        print("source_image :", tuple(batch["source_image"].shape))
        print("source_id    :", batch["source_id"].tolist())
        print("has_tags     :", batch["query_has_tags"].tolist())
        print("query_text[0]:", repr(batch["query_text"][0]))
        print("source_text[0]:", repr(batch["source_text"][0]))
        n_dropped = (~batch["query_has_tags"]).sum().item()
        print(f"tag-modality-dropped this batch: {n_dropped}/{len(batch['query_id'])}")
