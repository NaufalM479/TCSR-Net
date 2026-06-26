#!/usr/bin/env python3
"""
data_pipeline.py
================
Synthetic query generation + reference-aware split + ground-truth mapping
for the CBIR Anime near-duplicate retrieval project.

PIPELINE
  1. Load reference + distractor metadata (JSON).
  2. Clean tags  -> strip Danbooru meta/quality tags (highres, commentary, ...).
  3. Reference-aware split (70/15/15) on reference IDs -> DISJOINT, no leakage.
     Distractors are split alongside with the same ratios (separate RNG).
  4. For each reference, generate N synthetic queries at a chosen DIFFICULTY.
     Difficulty controls STRUCTURAL disruption (the lever that actually matters):
        easy    : mild — original "medium" profile (rotate +-15, crop 50-90%, jitter, noise, jpeg)
        medium  : crop 35-70%, rotate +-25, perspective, grayscale 10%, coarse dropout
        hard    : crop 20-50%, rotate +-40, strong perspective, grayscale 20%, strong jitter+dropout
        extreme : crop 10-35%, rotate +-50, grayscale 35% — query is a fragment, palette broken
        mixed   : cycle easy->medium->hard->extreme across the N queries of each ref, so every
                  source has a SPREAD of difficulties. RECOMMENDED: lets eval.py report
                  Recall@K *per difficulty band* (the "tags rescue hard queries" story).
     Why this matters: noise/jpeg/jitter are high-frequency and a CNN sails through them
     (image-only R@1 hit 0.88). The crop/perspective/grayscale knobs disrupt spatial
     structure + the colour-histogram shortcut, which is what makes matching genuinely hard.
  5. Save query images and write:
        annotations/mapping.csv   -> query -> source ground truth (+ tags, split, transforms, difficulty)
        annotations/gallery.csv   -> all references + distractors (+ tags, split, is_distractor)

REPRODUCIBLE
  Every query is seeded deterministically by (global_seed, source_id, query_index),
  so re-running regenerates byte-identical queries.

LAYOUT EXPECTED (relative to --data-root)
  data/
    gallery/        <id>.jpg          (reference images, ~2944)
    distractors/    <id>.jpg          (distractor images, ~2000)
    annotations/    reference_metadata.json, distractor_metadata.json
  -> creates data/queries/{train,val,test}/<id>_q<j>.jpg
  -> creates data/annotations/mapping.csv, gallery.csv

REQUIRES
  albumentations  (>=1.4, tested on 1.4.x AND 2.0.x)   opencv-python   numpy
  Version robustness is handled IN THIS FILE:
    - Transform params drifted between 1.4 and 2.0 (e.g. ImageCompression
      quality_lower/upper -> quality_range; GaussNoise var_limit -> std_range;
      CoarseDropout max_holes/... -> num_holes_range/...). The _mk() shims below try
      the NEW signature first and fall back to the OLD one. (Order matters: on 2.0.x
      the OLD kwargs do NOT raise -- they warn and are silently ignored -- so trying
      old-first would quietly use defaults.)
    - Seeding drifted too: albumentations 2.0 has its own RNG, so the global
      random.seed()/np.random.seed() that 1.4.x obeyed no longer controls it.
      seed_transform() sets BOTH the global seeds AND .set_random_seed() when present,
      so byte-identical regeneration holds on either version.

USAGE
  # validate on a handful first (writes only ~10 refs worth of queries):
  python data_pipeline.py --data-root ./data --limit 10 --difficulty hard
  # full run, recommended mixed-difficulty spread:
  python data_pipeline.py --data-root ./data --difficulty mixed
  # single fixed difficulty:
  python data_pipeline.py --data-root ./data --difficulty hard
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import albumentations as A


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
@dataclass
class Config:
    data_root: Path
    queries_per_ref: int = 5
    out_size: int = 384               # emitted query resolution (square)
    work_max_side: int = 512          # downscale large originals before transform
    split_ratios: tuple = (0.70, 0.15, 0.15)
    seed: int = 42
    min_tags: int = 0                 # drop refs with fewer than this many CLEAN tags (0 = keep all)
    difficulty: str = "mixed"         # easy | medium | hard | extreme | mixed
    # Optional manual overrides (None -> taken from the difficulty profile).
    # Kept for backward compat / one-off experiments; normally leave as None.
    jpeg_quality: tuple | None = None
    crop_scale: tuple | None = None
    drop_unreadable_distractors: bool = False  # opt-in: scan + drop corrupt distractors (Finding 3)
    limit: int | None = None          # cap number of refs (quick dry-run)

    # derived paths
    gallery_dir: Path = field(init=False)
    distractor_dir: Path = field(init=False)
    ann_dir: Path = field(init=False)
    query_dir: Path = field(init=False)

    def __post_init__(self):
        self.data_root = Path(self.data_root)
        self.gallery_dir = self.data_root / "gallery"
        self.distractor_dir = self.data_root / "distractors"
        self.ann_dir = self.data_root / "annotations"
        self.query_dir = self.data_root / "queries"


# Danbooru meta / quality tags: describe the FILE, not the visual content.
# Stripped by default so the tag modality carries real semantic signal.
META_TAGS = {
    "highres", "absurdres", "incredibly_absurdres", "lowres", "huge_filesize",
    "commentary", "commentary_request", "partial_commentary", "commentary_typo",
    "translated", "translation_request", "check_translation",
    "bad_id", "bad_pixiv_id", "bad_twitter_id", "md5_mismatch",
    "artist_name", "signature", "watermark", "web_address", "dated", "logo",
    "scan", "official_art", "game_cg", "non-web_source", "paid_reward_available",
    "wallpaper", "tagme", "has_bad_revision", "revision",
}


def clean_tags(tags: list[str]) -> list[str]:
    """Remove meta/quality tags; keep content + character + artist tags."""
    return [t for t in (tags or []) if t not in META_TAGS]


def normalize_tags_for_text(tags: list[str]) -> str:
    """
    Turn raw Danbooru tags into a natural-language-ish string for a FROZEN
    sentence encoder (MiniLM). MiniLM was trained on prose, so underscores and
    parenthetical qualifiers fragment its tokenizer and destroy the semantics
    we are relying on. Example:
        ["kayoko_(blue_archive)", "demon_horns", "long_hair"]
        -> "kayoko blue archive, demon horns, long hair"

    IMPORTANT: the dataloader MUST import THIS function (single source of truth)
    so the text fed at train time and eval time is normalized identically.
    Tag *corruption* (random dropout) is NOT done here — it belongs in the
    dataloader so it can vary per epoch. This function is deterministic.
    """
    parts = []
    for t in tags:
        t = t.replace("_(", " ").replace(")", "")   # kayoko_(blue_archive) -> kayoko blue_archive
        t = t.replace("_", " ").strip()
        if t:
            parts.append(t)
    return ", ".join(parts)


# --------------------------------------------------------------------------- #
# Difficulty profiles — the knob you discovered you needed to turn up.
#   Each profile parameterizes STRUCTURAL disruption. The high-impact levers are
#   crop_scale (fragment vs whole), perspective, rotate, and gray_p (kills the
#   colour-histogram shortcut). jpeg/noise/jitter are kept but they are NOT what
#   makes a query hard for a CNN.
# --------------------------------------------------------------------------- #
PROFILES: dict[str, dict] = {
    "easy": dict(   # == the original "medium" profile; near-trivial for image-only
        rotate=(-15, 15), shear=(-8, 8), translate=0.08, affine_scale=(0.9, 1.1),
        perspective=(0.02, 0.06), perspective_p=0.2, crop_scale=(0.5, 0.9),
        gray_p=0.0, cj=0.3, cj_sat=0.3, hue=0.08,
        cd_holes=4, cd_frac=0.10, cd_p=0.0, jpeg=(40, 80), oneof_p=0.5),
    "medium": dict(
        rotate=(-25, 25), shear=(-10, 10), translate=0.10, affine_scale=(0.85, 1.15),
        perspective=(0.04, 0.10), perspective_p=0.4, crop_scale=(0.35, 0.70),
        gray_p=0.10, cj=0.4, cj_sat=0.5, hue=0.15,
        cd_holes=6, cd_frac=0.15, cd_p=0.3, jpeg=(30, 75), oneof_p=0.55),
    "hard": dict(   # crop a FRAGMENT, break geometry + palette
        rotate=(-40, 40), shear=(-14, 14), translate=0.12, affine_scale=(0.80, 1.20),
        perspective=(0.06, 0.16), perspective_p=0.6, crop_scale=(0.20, 0.50),
        gray_p=0.20, cj=0.5, cj_sat=0.7, hue=0.25,
        cd_holes=8, cd_frac=0.20, cd_p=0.5, jpeg=(25, 70), oneof_p=0.6),
    "extreme": dict(
        rotate=(-50, 50), shear=(-16, 16), translate=0.15, affine_scale=(0.70, 1.25),
        perspective=(0.08, 0.20), perspective_p=0.7, crop_scale=(0.10, 0.35),
        gray_p=0.35, cj=0.6, cj_sat=0.8, hue=0.30,
        cd_holes=10, cd_frac=0.25, cd_p=0.6, jpeg=(20, 60), oneof_p=0.65),
}
# 'mixed' cycles these across the queries_per_ref queries of each reference.
MIXED_ORDER = ["easy", "medium", "hard", "extreme"]


def resolve_difficulty(cfg_difficulty: str, query_index: int) -> str:
    """For 'mixed', assign a level per query index (cycled). Else the fixed level."""
    if cfg_difficulty == "mixed":
        return MIXED_ORDER[query_index % len(MIXED_ORDER)]
    return cfg_difficulty


# --------------------------------------------------------------------------- #
# Version-robust transform shims (albumentations 1.4.x AND 2.0.x).
#   Try the NEW signature, fall back to OLD. Order matters: on 2.0.x the OLD
#   kwargs warn-and-ignore instead of raising, so old-first would silently use
#   defaults. New-first is correct on both.
# --------------------------------------------------------------------------- #
def _mk(build_new, build_old):
    try:
        return build_new()
    except Exception:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return build_old()


def _image_compression(lo: int, hi: int, p: float):
    return _mk(lambda: A.ImageCompression(quality_range=(lo, hi), p=p),
              lambda: A.ImageCompression(quality_lower=lo, quality_upper=hi, p=p))


def _gauss_noise(p: float):
    return _mk(lambda: A.GaussNoise(std_range=(0.04, 0.2), p=p),
              lambda: A.GaussNoise(var_limit=(10.0, 50.0), p=p))


def _coarse_dropout(n_holes: int, frac: float, p: float):
    # frac is the max hole size as a fraction of the image side.
    return _mk(
        lambda: A.CoarseDropout(
            num_holes_range=(1, n_holes),
            hole_height_range=(0.05, frac), hole_width_range=(0.05, frac),
            fill=0, p=p),
        lambda: A.CoarseDropout(
            max_holes=n_holes, min_holes=1,
            max_height=int(frac * 200), max_width=int(frac * 200), p=p),
    )


def seed_transform(transform, s: int) -> None:
    """Make a query byte-reproducible on BOTH albumentations versions.
    1.4.x obeys the global RNGs; 2.0.x has its own and needs set_random_seed."""
    random.seed(s)
    np.random.seed(s)
    if hasattr(transform, "set_random_seed"):
        transform.set_random_seed(s)


# --------------------------------------------------------------------------- #
# Transform builder — one ReplayCompose per difficulty profile.
# ReplayCompose lets applied_transforms() log exactly what fired per query.
# --------------------------------------------------------------------------- #
def build_transform(cfg: Config, difficulty: str) -> A.ReplayCompose:
    if difficulty not in PROFILES:
        raise ValueError(f"unknown difficulty '{difficulty}'. choices: {list(PROFILES)} (+ 'mixed')")
    P = dict(PROFILES[difficulty])
    # apply manual overrides if the user set them on Config
    if cfg.crop_scale is not None:
        P["crop_scale"] = tuple(cfg.crop_scale)
    if cfg.jpeg_quality is not None:
        P["jpeg"] = tuple(cfg.jpeg_quality)

    return A.ReplayCompose([
        A.LongestMaxSize(max_size=cfg.work_max_side, p=1.0),
        A.HorizontalFlip(p=0.5),
        A.Affine(
            rotate=P["rotate"], shear=P["shear"],
            translate_percent=(0.0, P["translate"]),
            scale=P["affine_scale"],
            border_mode=cv2.BORDER_REFLECT_101,
            p=0.8,
        ),
        A.Perspective(scale=P["perspective"], p=P["perspective_p"]),   # geometric, not pixel
        # Always emit a fixed square; aggressive scale -> query is a FRAGMENT.
        A.RandomResizedCrop(
            size=(cfg.out_size, cfg.out_size),
            scale=P["crop_scale"],
            ratio=(0.75, 1.33),
            p=1.0,
        ),
        A.ToGray(p=P["gray_p"]),                                       # kills colour-histogram shortcut
        A.ColorJitter(
            brightness=P["cj"], contrast=P["cj"],
            saturation=P["cj_sat"], hue=P["hue"], p=0.9,
        ),
        _coarse_dropout(P["cd_holes"], P["cd_frac"], P["cd_p"]),       # match on partial info
        A.OneOf([
            A.GaussianBlur(blur_limit=(3, 7)),
            A.MotionBlur(blur_limit=(3, 9)),
            _gauss_noise(1.0),
        ], p=P["oneof_p"]),
        _image_compression(P["jpeg"][0], P["jpeg"][1], 0.85),
    ])


def applied_transforms(replay: dict) -> str:
    """Extract names of transforms that actually fired (for per-transform analysis)."""
    names = []
    for t in replay.get("transforms", []):
        if not t.get("applied"):
            continue
        cls = t["__class_fullname__"].split(".")[-1]
        if cls == "OneOf":  # unwrap to the chosen inner transform
            for sub in t.get("transforms", []):
                if sub.get("applied"):
                    names.append(sub["__class_fullname__"].split(".")[-1])
        else:
            names.append(cls)
    return "|".join(names)


# --------------------------------------------------------------------------- #
# Splitting
# --------------------------------------------------------------------------- #
def split_ids(ids: list, ratios: tuple, seed: int) -> dict:
    """Reference-aware disjoint split -> {id: 'train'|'val'|'test'}."""
    ids = list(ids)
    random.Random(seed).shuffle(ids)
    n = len(ids)
    n_tr = int(n * ratios[0])
    n_va = int(n * ratios[1])
    out = {}
    for i in ids[:n_tr]:            out[i] = "train"
    for i in ids[n_tr:n_tr + n_va]: out[i] = "val"
    for i in ids[n_tr + n_va:]:     out[i] = "test"
    return out


def query_seed(base: int, src_id: int, j: int) -> int:
    """Deterministic, PYTHONHASHSEED-independent per-query seed."""
    return (base * 1_000_003 + int(src_id) * 101 + j) & 0xFFFFFFFF


# --------------------------------------------------------------------------- #
# IO helpers
# --------------------------------------------------------------------------- #
def load_metadata(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# --------------------------------------------------------------------------- #
# Verification + manifest (cheap insurance before ~100h of training)
# --------------------------------------------------------------------------- #
def verify_outputs(cfg: Config) -> bool:
    """
    Post-run integrity check. Confirms the two things that would silently ruin
    an experiment if broken:
      (A) NO LEAKAGE   — every source_id maps to exactly one split.
      (B) NO MISSING   — every query row points to a file that exists on disk.
    Returns True if all checks pass.
    """
    map_path = cfg.ann_dir / "mapping.csv"
    if not map_path.exists():
        print("[verify] FAIL: mapping.csv not found")
        return False

    src_splits: dict[str, set] = {}
    missing = 0
    total = 0
    with open(map_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            total += 1
            src_splits.setdefault(row["source_id"], set()).add(row["split"])
            if not (cfg.data_root / row["query_path"]).exists():
                missing += 1
                if missing <= 10:
                    print(f"[verify] missing query file: {row['query_path']}")

    leaked = {sid: s for sid, s in src_splits.items() if len(s) > 1}

    ok = True
    if leaked:
        ok = False
        print(f"[verify] FAIL: {len(leaked)} source_id(s) span multiple splits (LEAKAGE)")
        for sid, s in list(leaked.items())[:5]:
            print(f"           source {sid} -> {sorted(s)}")
    else:
        print(f"[verify] OK: no split leakage ({len(src_splits)} unique sources)")

    if missing:
        ok = False
        print(f"[verify] FAIL: {missing}/{total} query files missing on disk")
    else:
        print(f"[verify] OK: all {total} query files present")

    return ok


def write_manifest(cfg: Config, stats: dict) -> None:
    """Dump the exact config + resulting counts so each run is documented
    (reproducibility appendix material for the paper)."""
    levels_used = MIXED_ORDER if cfg.difficulty == "mixed" else [cfg.difficulty]
    manifest = {
        "seed": cfg.seed,
        "queries_per_ref": cfg.queries_per_ref,
        "out_size": cfg.out_size,
        "work_max_side": cfg.work_max_side,
        "split_ratios": list(cfg.split_ratios),
        "min_tags": cfg.min_tags,
        "difficulty": cfg.difficulty,
        "crop_scale_override": list(cfg.crop_scale) if cfg.crop_scale else None,
        "jpeg_quality_override": list(cfg.jpeg_quality) if cfg.jpeg_quality else None,
        "profiles_used": {lvl: PROFILES[lvl] for lvl in levels_used},
        **stats,
    }
    path = cfg.ann_dir / "pipeline_manifest.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"[write] {path}")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(cfg: Config) -> None:
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)

    refs = load_metadata(cfg.ann_dir / "reference_metadata.json")
    dists = load_metadata(cfg.ann_dir / "distractor_metadata.json")

    # ---- clean tags -------------------------------------------------------- #
    for r in refs:
        r["clean_tags"] = clean_tags(r.get("tags", []))
    for d in dists:
        d["clean_tags"] = clean_tags(d.get("tags", []))

    # ---- optional min-tag filter ------------------------------------------ #
    if cfg.min_tags > 0:
        before = len(refs)
        refs = [r for r in refs if len(r["clean_tags"]) >= cfg.min_tags]
        print(f"[filter] dropped {before - len(refs)} refs with < {cfg.min_tags} clean tags")

    if cfg.limit:
        refs = refs[:cfg.limit]

    # ---- tag distribution (so you can SEE the sparsity) -------------------- #
    counts = [len(r["clean_tags"]) for r in refs]
    if counts:
        print(f"[tags] refs={len(refs)}  min={min(counts)}  max={max(counts)}  "
              f"mean={np.mean(counts):.1f}  median={int(np.median(counts))}  "
              f"zero-tag={sum(c == 0 for c in counts)}  "
              f"<=2-tag={sum(c <= 2 for c in counts)}")

    # ---- splits ------------------------------------------------------------ #
    ref_split = split_ids([r["id"] for r in refs], cfg.split_ratios, cfg.seed)
    dist_split = split_ids([d["id"] for d in dists], cfg.split_ratios, cfg.seed + 1)
    n_tr = sum(v == "train" for v in ref_split.values())
    n_va = sum(v == "val" for v in ref_split.values())
    n_te = sum(v == "test" for v in ref_split.values())
    print(f"[split] refs  train={n_tr}  val={n_va}  test={n_te}")

    # ---- output dirs ------------------------------------------------------- #
    for s in ("train", "val", "test"):
        (cfg.query_dir / s).mkdir(parents=True, exist_ok=True)

    # ---- optional: scan + drop unreadable distractors (Finding 3) ---------- #
    # Distractors are never opened during query gen, so corrupt ones (PIL/cv2
    # "cannot identify image file") survive into the eval gallery and inflate its
    # size with dead rows. Opt-in (default off) to keep gallery.csv reproducible.
    n_bad_dist = 0
    if cfg.drop_unreadable_distractors:
        kept = []
        for d in dists:
            if cv2.imread(str(cfg.data_root / d["path"])) is None:
                n_bad_dist += 1
                if n_bad_dist <= 10:
                    print(f"[distractor] unreadable, dropped: {d['path']}")
            else:
                kept.append(d)
        if n_bad_dist:
            print(f"[distractor] dropped {n_bad_dist} unreadable distractors "
                  f"({len(kept)}/{len(dists)} kept)")
        dists = kept

    # ---- gallery.csv (the searchable database, per split) ------------------ #
    # tags      = raw cleaned tags (space-joined) -> ground truth, supports the
    #             multi-hot encoder ablation.
    # tags_text = MiniLM-ready normalized form (shared normalize_tags_for_text).
    gal_path = cfg.ann_dir / "gallery.csv"
    with open(gal_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "image_path", "tags", "tags_text", "split", "is_distractor"])
        for r in refs:
            w.writerow([r["id"], r["path"], " ".join(r["clean_tags"]),
                        normalize_tags_for_text(r["clean_tags"]), ref_split[r["id"]], 0])
        for d in dists:
            w.writerow([d["id"], d["path"], " ".join(d["clean_tags"]),
                        normalize_tags_for_text(d["clean_tags"]), dist_split[d["id"]], 1])
    print(f"[write] {gal_path}  ({len(refs)} refs + {len(dists)} distractors)")

    # ---- query generation + mapping.csv ------------------------------------ #
    # Build one ReplayCompose per difficulty level we'll actually use (cached).
    levels_used = MIXED_ORDER if cfg.difficulty == "mixed" else [cfg.difficulty]
    transforms = {lvl: build_transform(cfg, lvl) for lvl in levels_used}
    print(f"[transform] difficulty={cfg.difficulty}  levels={levels_used}")

    map_path = cfg.ann_dir / "mapping.csv"
    n_refs_done = 0
    n_queries = 0
    n_unreadable = 0
    per_level = {lvl: 0 for lvl in levels_used}

    with open(map_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["query_id", "query_path", "source_id", "source_path",
                    "split", "difficulty", "transforms", "query_tags", "query_tags_text"])
        for r in refs:
            src_abs = cfg.data_root / r["path"]
            img = cv2.imread(str(src_abs))
            if img is None:
                n_unreadable += 1
                if n_unreadable <= 10:
                    print(f"[warn] unreadable image, skipped: {src_abs}")
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            split = ref_split[r["id"]]
            tags_str = " ".join(r["clean_tags"])
            tags_text = normalize_tags_for_text(r["clean_tags"])

            for j in range(cfg.queries_per_ref):
                lvl = resolve_difficulty(cfg.difficulty, j)
                transform = transforms[lvl]
                s = query_seed(cfg.seed, r["id"], j)
                seed_transform(transform, s)          # reproducible on 1.4.x AND 2.0.x

                out = transform(image=img)
                q_img = out["image"]
                tlist = applied_transforms(out["replay"])

                qid = f"{r['id']}_q{j}"
                rel = f"queries/{split}/{qid}.jpg"
                cv2.imwrite(
                    str(cfg.data_root / rel),
                    cv2.cvtColor(q_img, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 95],
                )
                w.writerow([qid, rel, r["id"], r["path"], split, lvl, tlist, tags_str, tags_text])
                n_queries += 1
                per_level[lvl] += 1

            n_refs_done += 1
            if n_refs_done % 200 == 0:
                print(f"  [{n_refs_done}/{len(refs)}] refs -> {n_queries} queries")

    print(f"[write] {map_path}")
    print(f"[done]  {n_refs_done} refs -> {n_queries} queries  "
          f"(unreadable skipped: {n_unreadable})")
    print(f"[difficulty] per-level query counts: {per_level}")

    # ---- manifest + integrity verification --------------------------------- #
    write_manifest(cfg, {
        "n_refs_used": n_refs_done,
        "n_distractors": len(dists),
        "n_unreadable_distractors_dropped": n_bad_dist,
        "n_queries": n_queries,
        "n_unreadable": n_unreadable,
        "per_level_query_counts": per_level,
        "split_counts": {"train": n_tr, "val": n_va, "test": n_te},
    })
    verify_outputs(cfg)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CBIR Anime synthetic query + split pipeline")
    p.add_argument("--data-root", required=True, help="path to the data/ directory")
    p.add_argument("--queries-per-ref", type=int, default=5)
    p.add_argument("--out-size", type=int, default=384)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--min-tags", type=int, default=0,
                   help="drop refs with fewer than N clean tags (0 = keep all)")
    p.add_argument("--limit", type=int, default=None,
                   help="cap number of refs for a quick dry-run")
    p.add_argument("--difficulty", default="mixed",
                   choices=["easy", "medium", "hard", "extreme", "mixed"],
                   help="corruption strength. 'mixed' (default) cycles easy->extreme "
                        "across the queries of each ref -> per-difficulty eval breakdown.")
    p.add_argument("--crop-scale", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                   help="override the profile's RandomResizedCrop scale (e.g. 0.2 0.5)")
    p.add_argument("--jpeg-quality", type=int, nargs=2, default=None, metavar=("LO", "HI"),
                   help="override the profile's JPEG quality range (e.g. 25 70)")
    p.add_argument("--drop-unreadable-distractors", action="store_true",
                   help="scan distractor images and drop corrupt ones from gallery.csv (Finding 3)")
    p.add_argument("--verify-only", action="store_true",
                   help="skip generation; just re-check existing output for leakage + missing files")
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    cfg = Config(
        data_root=a.data_root,
        queries_per_ref=a.queries_per_ref,
        out_size=a.out_size,
        seed=a.seed,
        min_tags=a.min_tags,
        difficulty=a.difficulty,
        crop_scale=tuple(a.crop_scale) if a.crop_scale else None,
        jpeg_quality=tuple(a.jpeg_quality) if a.jpeg_quality else None,
        drop_unreadable_distractors=a.drop_unreadable_distractors,
        limit=a.limit,
    )
    if a.verify_only:
        ok = verify_outputs(cfg)
        raise SystemExit(0 if ok else 1)
    main(cfg)