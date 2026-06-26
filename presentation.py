#!/usr/bin/env python3
"""
presentation.py
===============
Interactive Qt6 demo for the CBIR Anime multimodal retrieval model.

  [ drag/drop or browse an image ]   [ tags: 1girl, long_hair, ...  (or blank) ]
                          [  Search  ]
  -> top-5 gallery matches (thumbnail + similarity score)
     hover a result -> tooltip with score, the query's gate weight, and the
     match's catalogued Danbooru tags.

MODES (decided automatically from what you provide)
  image + tags   -> full fusion (gate blends both)         "the real thing"
  image + blank  -> has_tags=False -> pure-image path       "Google-Lens-like"
  (no image)     -> blocked; an image is always required.

GALLERY INDEX (precompute once, reuse on any machine)
  The gallery is encoded ONCE into a cache file (.pt) holding embeddings + ids +
  paths + tags. Build it on your workstation, copy the .pt (and the gallery image
  folder) to the laptop, and the demo loads instantly -- no re-encoding, no GPU
  needed at presentation time.

  build (workstation):
    python presentation.py --build-index \
        --ckpt ./runs/resnet50_gated_mixed_variable_dropout/best.pt \
        --data-root ./data --split val --index-cache ./demo_index.pt
  run (laptop):
    python presentation.py \
        --ckpt ./runs/resnet50_gated_mixed_variable_dropout/best.pt \
        --data-root ./data --index-cache ./demo_index.pt

NOTE the image transform and tag normalizer below are exact copies of
data_loader.build_image_transform(train=False) and
data_pipeline.normalize_tags_for_text -- replicated so the demo stays
dependency-light (no albumentations/cv2/pandas needed). They must match the
training/eval preprocessing or retrieval silently degrades.

REQUIRES
  torch torchvision transformers timm pillow PyQt6   (+ model.py alongside)
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import torch
import torchvision.transforms as T
from PIL import Image

from model import build_model


# --------------------------------------------------------------------------- #
# Preprocessing — EXACT copies of the project's eval-time transform + tag norm.
# (kept inline so the demo doesn't drag in albumentations/cv2/pandas)
# --------------------------------------------------------------------------- #
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_eval_transform(image_size: int = 224) -> T.Compose:
    resize = int(round(image_size * 1.15))            # 224 -> 258
    return T.Compose([
        T.Resize(resize),
        T.CenterCrop(image_size),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def normalize_tags_for_text(tags: list[str]) -> str:
    """Mirror of data_pipeline.normalize_tags_for_text (single source of truth
    lives there). kayoko_(blue_archive) -> 'kayoko blue archive'."""
    parts = []
    for t in tags:
        t = t.replace("_(", " ").replace(")", "")
        t = t.replace("_", " ").strip()
        if t:
            parts.append(t)
    return ", ".join(parts)


# --------------------------------------------------------------------------- #
# Tag sanitization for free-form user input
# --------------------------------------------------------------------------- #
_VOWELS = set("aeiou")


def sanitize_user_tags(raw: str) -> tuple[str, bool, list[str]]:
    """Turn whatever the user typed into a MiniLM-ready string.

    Handles both Danbooru-style ("1girl, long_hair, blue_eyes") and natural
    language ("a girl standing in a flower field"). Splits on commas, strips
    underscores/parens via the shared normalizer.

    Returns (normalized_text, has_tags, warnings).
      has_tags is False iff the input is empty after cleaning -> pure-image path.
      warnings lists tokens that look like gibberish (no vowel, length>4) so the
      UI can flag "garbage in, garbage out" without blocking.
    """
    raw = (raw or "").strip()
    if not raw:
        return "", False, []
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        return "", False, []
    text = normalize_tags_for_text(parts)
    if not text:
        return "", False, []
    warnings = []
    for tok in text.replace(",", " ").split():
        low = tok.lower()
        if len(low) > 4 and not (_VOWELS & set(low)) and low.isalpha():
            warnings.append(tok)
    return text, True, warnings


# --------------------------------------------------------------------------- #
# Inference engine (no Qt — importable + testable on its own)
# --------------------------------------------------------------------------- #
class InferenceEngine:
    def __init__(self, ckpt_path: str, device: str | None = None, image_size: int = 224):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        a = ckpt.get("args", {})
        self.backbone = a.get("backbone", "resnet50")
        self.fusion = a.get("fusion", "gated")
        self.embed_dim = a.get("embed_dim", 512)
        self.image_size = a.get("image_size", image_size)
        self.model = build_model(backbone=self.backbone, fusion=self.fusion,
                                 embed_dim=self.embed_dim, freeze_backbone=True).to(self.device)
        self.model.load_state_dict(ckpt["model"], strict=False)
        self.model.eval()
        self.tf = build_eval_transform(self.image_size)

    def preprocess(self, pil_img: Image.Image) -> torch.Tensor:
        return self.tf(pil_img.convert("RGB")).unsqueeze(0)   # [1,3,H,W]

    @torch.no_grad()
    def encode(self, img_tensor: torch.Tensor, text: str, has_tags: bool):
        """Returns (emb [1,D] cpu, gate_weight float|None)."""
        ht = torch.tensor([has_tags], dtype=torch.bool)
        out = self.model(img_tensor.to(self.device), [text], ht, None, return_aux=True)
        emb, aux = out if isinstance(out, tuple) else (out, {})
        gate = float(aux["image_gate_weight"]) if "image_gate_weight" in aux else None
        return emb.float().cpu(), gate

    @torch.no_grad()
    def encode_gallery_item(self, pil_img: Image.Image, text: str) -> torch.Tensor:
        """Gallery is always encoded fully-tagged (the deployment index)."""
        emb, _ = self.encode(self.preprocess(pil_img), text, has_tags=bool(text))
        return emb

    @torch.no_grad()
    def search(self, pil_img: Image.Image, raw_tags: str, index, top_k: int = 5):
        """Returns (results, info). results = list of dicts {id,path,tags,score}.
        info = {gate, has_tags, text, warnings}."""
        text, has_tags, warns = sanitize_user_tags(raw_tags)
        q_emb, gate = self.encode(self.preprocess(pil_img), text, has_tags)
        sims = (q_emb @ index["emb"].t()).squeeze(0)          # [N]
        k = min(top_k, sims.numel())
        top = torch.topk(sims, k)
        results = []
        for score, idx in zip(top.values.tolist(), top.indices.tolist()):
            results.append({
                "id": int(index["ids"][idx]),
                "path": index["paths"][idx],
                "tags": index["tags"][idx],
                "score": float(score),
            })
        return results, {"gate": gate, "has_tags": has_tags, "text": text, "warnings": warns}


# --------------------------------------------------------------------------- #
# Gallery index build / load
# --------------------------------------------------------------------------- #
def build_index(engine: InferenceEngine, data_root: str, split: str,
                include_distractors: bool, cache_path: str, progress=None):
    """Encode every gallery item once and cache (emb, ids, paths, tags).
    split="all" indexes the entire gallery regardless of split column."""
    root = Path(data_root)
    rows = []
    with open(root / "annotations" / "gallery.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if split != "all" and r["split"] != split:
                continue
            if not include_distractors and int(r.get("is_distractor", 0)) == 1:
                continue
            rows.append(r)

    embs, ids, paths, tags = [], [], [], []
    t0 = time.time()
    for i, r in enumerate(rows):
        p = root / r["image_path"]
        try:
            img = Image.open(p)
            text = r.get("tags_text") or ""
            emb = engine.encode_gallery_item(img, text)
        except Exception as e:
            print(f"[index] skip unreadable {r['image_id']}: {e}")
            continue
        embs.append(emb)
        ids.append(int(r["image_id"]))
        paths.append(r["image_path"])
        tags.append(r.get("tags") or "")
        if progress and (i % 25 == 0):
            progress(i + 1, len(rows))
    index = {
        "emb": torch.cat(embs),                 # [N, D], L2-normalized
        "ids": torch.tensor(ids, dtype=torch.long),
        "paths": paths,
        "tags": tags,
        "meta": {"split": split, "n": len(ids), "backbone": engine.backbone,
                 "fusion": engine.fusion, "embed_dim": engine.embed_dim},
    }
    torch.save(index, cache_path)
    print(f"[index] built {len(ids)} items in {time.time()-t0:.1f}s -> {cache_path}")
    return index


def load_index(cache_path: str):
    idx = torch.load(cache_path, map_location="cpu", weights_only=False)
    print(f"[index] loaded {idx['meta']['n']} items from {cache_path} "
          f"(backbone={idx['meta']['backbone']} fusion={idx['meta']['fusion']})")
    return idx


# --------------------------------------------------------------------------- #
# Qt6 GUI
# --------------------------------------------------------------------------- #
def launch_gui(engine: InferenceEngine, index, data_root: str, top_k: int = 5):
    from PyQt6.QtWidgets import (
        QApplication, QMainWindow, QWidget, QLabel, QLineEdit, QPushButton,
        QVBoxLayout, QHBoxLayout, QGridLayout, QFileDialog, QFrame,
    )
    from PyQt6.QtGui import QPixmap, QImage, QDragEnterEvent, QDropEvent
    from PyQt6.QtCore import Qt, QThread, pyqtSignal

    root = Path(data_root)

    def pil_to_pixmap(pil_img: Image.Image, size: int) -> QPixmap:
        img = pil_img.convert("RGB")
        img.thumbnail((size, size))
        data = img.tobytes("raw", "RGB")
        qimg = QImage(data, img.width, img.height, img.width * 3, QImage.Format.Format_RGB888)
        return QPixmap.fromImage(qimg)

    class DropImage(QLabel):
        """Image drop target + click-to-browse. Holds the current PIL image."""
        def __init__(self):
            super().__init__("Drag an image here\nor click to browse")
            self.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.setFixedSize(320, 320)
            self.setStyleSheet("QLabel{border:2px dashed #888;border-radius:8px;color:#888;}")
            self.setAcceptDrops(True)
            self.pil = None

        def _set(self, path):
            try:
                self.pil = Image.open(path).convert("RGB")
                self.setPixmap(pil_to_pixmap(self.pil, 316))
            except Exception as e:
                self.setText(f"could not load image:\n{e}")
                self.pil = None

        def mousePressEvent(self, _):
            fn, _ = QFileDialog.getOpenFileName(
                self, "Choose image", "", "Images (*.png *.jpg *.jpeg *.webp *.bmp)")
            if fn:
                self._set(fn)

        def dragEnterEvent(self, e: QDragEnterEvent):
            if e.mimeData().hasUrls():
                e.acceptProposedAction()

        def dropEvent(self, e: QDropEvent):
            urls = e.mimeData().urls()
            if urls:
                self._set(urls[0].toLocalFile())

    class SearchWorker(QThread):
        done = pyqtSignal(list, dict)
        failed = pyqtSignal(str)

        def __init__(self, pil, tags):
            super().__init__()
            self.pil, self.tags = pil, tags

        def run(self):
            try:
                results, info = engine.search(self.pil, self.tags, index, top_k=top_k)
                self.done.emit(results, info)
            except Exception as e:
                self.failed.emit(str(e))

    class ResultThumb(QFrame):
        def __init__(self):
            super().__init__()
            self.setFixedSize(170, 200)
            v = QVBoxLayout(self)
            self.img = QLabel(); self.img.setFixedSize(150, 150)
            self.img.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.cap = QLabel(""); self.cap.setAlignment(Qt.AlignmentFlag.AlignCenter)
            v.addWidget(self.img); v.addWidget(self.cap)

        def show_result(self, rank, res, gate, has_tags):
            try:
                self.img.setPixmap(pil_to_pixmap(Image.open(root / res["path"]), 148))
            except Exception:
                self.img.setText("(missing)")
            self.cap.setText(f"#{rank}  {res['score']:.3f}")
            gate_txt = f"{gate:.3f}" if gate is not None else "n/a"
            lean = ("— leaning IMAGE" if (gate or 0) > 0.55 else
                    "— leaning TAGS" if (gate or 1) < 0.45 else "— balanced") if gate is not None else ""
            mode = "image+tags (fusion)" if has_tags else "image-only (no tags)"
            self.setToolTip(
                f"<b>match id:</b> {res['id']}<br>"
                f"<b>similarity:</b> {res['score']:.4f}<br>"
                f"<b>query mode:</b> {mode}<br>"
                f"<b>query gate weight:</b> {gate_txt} {lean}<br>"
                f"<b>catalogued tags:</b> {res['tags'][:300]}"
            )

    class Main(QMainWindow):
        def __init__(self):
            super().__init__()
            self.setWindowTitle("CBIR Anime — multimodal retrieval demo")
            cw = QWidget(); self.setCentralWidget(cw)
            outer = QVBoxLayout(cw)

            top = QHBoxLayout()
            self.drop = DropImage()
            top.addWidget(self.drop)

            right = QVBoxLayout()
            right.addWidget(QLabel("Tags (comma-separated; blank = image-only):"))
            self.tags = QLineEdit(); self.tags.setPlaceholderText("1girl, long_hair, blue_eyes  —  or leave blank")
            right.addWidget(self.tags)
            self.btn = QPushButton("Search"); self.btn.clicked.connect(self.on_search)
            right.addWidget(self.btn)
            self.status = QLabel(""); self.status.setWordWrap(True)
            right.addWidget(self.status)
            right.addStretch(1)
            top.addLayout(right)
            outer.addLayout(top)

            outer.addWidget(QLabel("Top matches (hover for details):"))
            grid = QGridLayout()
            self.thumbs = [ResultThumb() for _ in range(top_k)]
            for i, t in enumerate(self.thumbs):
                grid.addWidget(t, 0, i)
            outer.addLayout(grid)

        def on_search(self):
            if self.drop.pil is None:
                self.status.setText("⚠ Please provide an image first.")
                return
            self.btn.setEnabled(False)
            self.status.setText("searching…")
            self.worker = SearchWorker(self.drop.pil, self.tags.text())
            self.worker.done.connect(self.on_done)
            self.worker.failed.connect(self.on_fail)
            self.worker.start()

        def on_done(self, results, info):
            self.btn.setEnabled(True)
            for i, t in enumerate(self.thumbs):
                if i < len(results):
                    t.show_result(i + 1, results[i], info["gate"], info["has_tags"])
                else:
                    t.img.clear(); t.cap.setText(""); t.setToolTip("")
            mode = "image + tags (fusion)" if info["has_tags"] else "image-only (no tags → pure-image fallback)"
            gate = f"{info['gate']:.3f}" if info["gate"] is not None else "n/a"
            msg = f"mode: {mode}   |   query gate weight: {gate}"
            if info["warnings"]:
                msg += f"   |   ⚠ odd tokens (garbage-in/garbage-out): {', '.join(info['warnings'][:5])}"
            self.status.setText(msg)

        def on_fail(self, err):
            self.btn.setEnabled(True)
            self.status.setText(f"⚠ search failed: {err}")

    app = QApplication(sys.argv)
    w = Main(); w.resize(960, 640); w.show()
    sys.exit(app.exec())


# --------------------------------------------------------------------------- #
def parse_args():
    p = argparse.ArgumentParser(description="Qt6 CBIR retrieval demo")
    p.add_argument("--ckpt", required=True, help="trained checkpoint (best.pt)")
    p.add_argument("--data-root", required=True, help="dataset root (has annotations/ + gallery/)")
    p.add_argument("--index-cache", default="./demo_index.pt", help="gallery index .pt path")
    p.add_argument("--build-index", action="store_true", help="(re)build the gallery index then exit unless --run")
    p.add_argument("--run", action="store_true", help="launch GUI after building index")
    p.add_argument("--split", default="val", choices=["train", "val", "test", "all"],
                  help="which split to index (all = entire gallery)")
    p.add_argument("--no-distractors", action="store_true")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--device", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    engine = InferenceEngine(args.ckpt, device=args.device)
    print(f"[engine] {engine.backbone} fusion={engine.fusion} dim={engine.embed_dim} device={engine.device}")

    if args.build_index:
        index = build_index(engine, args.data_root, args.split,
                            include_distractors=not args.no_distractors,
                            cache_path=args.index_cache,
                            progress=lambda i, n: print(f"  indexing {i}/{n}", end="\r"))
        print()
        if not args.run:
            return
    else:
        if not Path(args.index_cache).exists():
            print(f"[error] index cache not found: {args.index_cache}\n"
                  f"        build it first with --build-index")
            sys.exit(1)
        index = load_index(args.index_cache)

    launch_gui(engine, index, args.data_root, top_k=args.top_k)


if __name__ == "__main__":
    main()