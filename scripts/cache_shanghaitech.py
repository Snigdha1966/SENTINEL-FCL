"""Cache ShanghaiTech Campus frozen ResNet-18 features + per-frame GT. GPU-ONLY.

ShanghaiTech is frame-level like Avenue, so we use the SAME frozen ResNet-18. Frames are
decoded jpgs under `.../frames/<clip>/NNN.jpg`; per-frame test GT is `.../label/<clip>.npy`.

    python scripts/cache_shanghaitech.py --data_root data --backbone resnet18

Output under <data_root>/cache/shanghaitech/<backbone>/:
    train_emb.pt, train_meta.pt, test_emb.pt, test_labels.pt, test_meta.pt, manifest.json
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True  # some ShanghaiTech jpgs are slightly truncated

from sentinel.backbone.factory import build_backbone, build_transform, default_image_size
from sentinel.utils import assert_cuda, get_device


def _find(root: Path, name: str) -> Path | None:
    hits = [p for p in root.rglob(name) if p.is_dir()]
    return sorted(hits, key=lambda p: len(p.parts))[0] if hits else None


def _num(s):
    m = re.findall(r"\d+", s)
    return int("".join(m)) if m else 0


@torch.no_grad()
def _embed_clip(frame_dir: Path, backbone, transform, device, batch=256):
    imgs = sorted(frame_dir.glob("*.jpg"), key=lambda p: _num(p.stem))
    feats, buf = [], []
    for p in imgs:
        buf.append(transform(Image.open(p).convert("RGB")))
        if len(buf) == batch:
            feats.append(backbone(torch.stack(buf).to(device)).cpu()); buf = []
    if buf:
        feats.append(backbone(torch.stack(buf).to(device)).cpu())
    return (torch.cat(feats, 0) if feats else torch.empty(0)), len(imgs)


def main() -> None:
    assert_cuda()
    device = get_device()
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--backbone", default="resnet18")
    args = ap.parse_args()
    root = Path(args.data_root) / "shanghaitech"

    tr_frames = _find(root / "train", "frames")
    te_frames = _find(root / "test", "frames")
    te_label = _find(root / "test", "label")
    assert tr_frames and te_frames, f"frames dirs not found under {root}"
    print(f"[sh] train={tr_frames} test={te_frames} label={te_label}")

    backbone, feat_dim = build_backbone(args.backbone, frozen=True)
    backbone = backbone.to(device).eval()
    transform = build_transform(default_image_size(args.backbone))

    # train (normal only)
    tr_feats, tr_clip = [], []
    for ci, cdir in enumerate(sorted([d for d in tr_frames.iterdir() if d.is_dir()], key=lambda p: p.name)):
        f, n = _embed_clip(cdir, backbone, transform, device)
        if n == 0:
            continue
        tr_feats.append(f); tr_clip += [ci] * f.shape[0]
    train_emb = torch.cat(tr_feats, 0)
    print(f"[sh] train frames: {train_emb.shape[0]}")

    # test (labelled per frame)
    te_feats, te_lab, te_clip = [], [], []
    for ci, cdir in enumerate(sorted([d for d in te_frames.iterdir() if d.is_dir()], key=lambda p: p.name)):
        f, n = _embed_clip(cdir, backbone, transform, device)
        if n == 0:
            continue
        lab = np.zeros(n, dtype=np.int64)
        if te_label is not None:
            lp = te_label / f"{cdir.name}.npy"
            if lp.exists():
                arr = np.load(lp).astype(np.int64).reshape(-1)
                m = min(len(arr), n); lab[:m] = (arr[:m] != 0)
        te_feats.append(f); te_lab += list(lab); te_clip += [ci] * f.shape[0]
    test_emb = torch.cat(te_feats, 0)
    test_labels = torch.tensor(te_lab, dtype=torch.long)
    print(f"[sh] test frames: {test_emb.shape[0]} anomalous={int(test_labels.sum())}")

    out = Path(args.data_root) / "cache" / "shanghaitech" / args.backbone
    out.mkdir(parents=True, exist_ok=True)
    torch.save(train_emb, out / "train_emb.pt")
    torch.save({"clip": torch.tensor(tr_clip)}, out / "train_meta.pt")
    torch.save(test_emb, out / "test_emb.pt")
    torch.save(test_labels, out / "test_labels.pt")
    torch.save({"clip": torch.tensor(te_clip)}, out / "test_meta.pt")
    manifest = {"dataset": "shanghaitech", "backbone": args.backbone, "feat_dim": feat_dim,
                "n_train": int(train_emb.shape[0]), "n_test": int(test_emb.shape[0]),
                "n_test_anomalous": int(test_labels.sum()), "device": torch.cuda.get_device_name(0)}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
