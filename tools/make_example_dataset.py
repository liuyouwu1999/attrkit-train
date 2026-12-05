#!/usr/bin/env python3
"""Generate a tiny synthetic dataset so the basic train command runs out of the box.

Each image is a plain background with a few colored rectangles; the color encodes the
attribute value, so the model can actually learn `type` from pixels. Output layout:

    <out>/{images,labels}/{train,val}/...  +  data.yaml (nc:1 vehicle, type: bus/car/truck)

Label lines follow the attribute label format: `cls cx cy w h a1 a2...`,
a = value index of the class's attribute group.

Usage:
    python tools/make_example_dataset.py --out datasets/example-vehicle
    yolo detect train data=datasets/example-vehicle/data.yaml \\
        model=cfg/models/26/yolo26-attr-n.yaml imgsz=416 epochs=20 batch=8
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

COLORS = {0: (0, 140, 255), 1: (255, 160, 40), 2: (40, 40, 220)}


def make_split(root: Path, split: str, n: int, size: int, rng: random.Random) -> None:
    import cv2
    import numpy as np

    img_dir = root / "images" / split
    lbl_dir = root / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        img = np.full((size, size, 3), 200, dtype=np.uint8)
        img[:, :, 0] = 180
        lines = []
        for _ in range(rng.randint(1, 3)):
            bw = rng.randint(size // 4, size // 2)
            bh = rng.randint(size // 5, size // 3)
            x0 = rng.randint(0, size - bw - 1)
            y0 = rng.randint(0, size - bh - 1)
            value = rng.randint(0, 2)
            cv2.rectangle(img, (x0, y0), (x0 + bw, y0 + bh), COLORS[value], -1)
            lines.append(
                f"0 {(x0 + bw / 2) / size:.6f} {(y0 + bh / 2) / size:.6f}"
                f" {bw / size:.6f} {bh / size:.6f} {value}"
            )
        cv2.imwrite(str(img_dir / f"{i:03d}.jpg"), img)
        (lbl_dir / f"{i:03d}.txt").write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, help="output dataset directory")
    ap.add_argument("--train", type=int, default=12, help="train image count")
    ap.add_argument("--val", type=int, default=4, help="val image count")
    ap.add_argument("--size", type=int, default=320, help="image size (square)")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    root = Path(args.out).expanduser().resolve()
    rng = random.Random(args.seed)
    make_split(root, "train", args.train, args.size, rng)
    make_split(root, "val", args.val, args.size, rng)
    (root / "data.yaml").write_text(
        f"path: {root}\n"
        "train: images/train\n"
        "val: images/val\n\n"
        "nc: 1\n"
        "names: {0: vehicle}\n"
        "attributes:\n"
        "  0:\n"
        "    type: [bus, car, truck]\n"
    )
    print(f"dataset ready: {root} (train {args.train} / val {args.val})")
    print(f"next: yolo detect train data={root / 'data.yaml'} "
          "model=cfg/models/26/yolo26-attr-n.yaml imgsz=416 epochs=20 batch=8")


if __name__ == "__main__":
    main()
