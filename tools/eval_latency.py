#!/usr/bin/env python3
"""Deployment size and latency for the three schemes (split / two-stage / attr).

Size: parameter count (.pt) and ONNX file size (the deployment artifact, one2one export).
Latency: end-to-end per image (preprocess + forward + decode), batch 1, 40 val images,
warmup 5, mean and std over 3 runs.
- GPU: PyTorch .pt inference (`yolo predict` default path; detection+latency only, no
  attribute decode on this side).
- CPU: ONNX Runtime CPUExecutionProvider (the deployment path).

The two-stage latency includes cropping every detected box and a classifier forward;
the attribute model's decode includes the per-row attribute argmax.

Usage (patched ultralytics==8.4.225 env):
    python tools/eval_latency.py --data-root datasets/vehicle_attr \\
        --det runs/det/weights/best.pt --cls runs/cls/weights/best.pt \\
        --split runs/det3/weights/best.pt --attr runs/attr/weights/best.pt \\
        --attr-onnx export/best.onnx --out latency.json
"""
from __future__ import annotations

import argparse
import json
import shutil
import statistics
import time
from pathlib import Path

import cv2
import numpy as np

CONF = 0.25
NMS_IOU = 0.45


def valid_box(b):
    return b[2] > b[0] and b[3] > b[1]


def crop_box(img, box):
    """Same crop the classifier was trained on (square, 10% expand, 128x128)."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    s = max(x2 - x1, y2 - y1) * 1.1
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    nx1, ny1 = max(0, int(cx - s / 2)), max(0, int(cy - s / 2))
    nx2, ny2 = min(w, int(cx + s / 2)), min(h, int(cy + s / 2))
    c = img[ny1:ny2, nx1:nx2]
    return cv2.resize(c, (128, 128)) if c.size else None


def ensure_onnx(weights: str, imgsz: int, onnx_dir: Path, name: str) -> Path:
    """Export once to onnx_dir/<name>.onnx (stripped metadata, like the attr export)."""
    out = onnx_dir / f"{name}.onnx"
    if out.exists():
        return out
    from ultralytics import YOLO
    p = YOLO(weights).export(format="onnx", imgsz=imgsz, dynamic=False)
    shutil.copy(p, out)
    Path(p).unlink(missing_ok=True)
    strip = Path(__file__).with_name("strip_metadata.py")
    if strip.exists():
        import subprocess
        import sys
        subprocess.run([sys.executable, str(strip), str(out)], check=False)
    return out


def bench(fn, imgs, warmup=5, runs=3):
    for im in imgs[:warmup]:
        fn(im)
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        for im in imgs:
            fn(im)
        ts.append((time.perf_counter() - t0) / len(imgs) * 1000)
    return [round(statistics.mean(ts), 1), round(statistics.pstdev(ts), 1)]


def gpu_runners(det_w, det3_w, attr_w, cls_w, imgsz):
    from ultralytics import YOLO
    m_det, m_det3, m_attr, m_cls = YOLO(det_w), YOLO(det3_w), YOLO(attr_w), YOLO(cls_w)

    def split(img):
        m_det3.predict(img, conf=CONF, iou=NMS_IOU, imgsz=imgsz, verbose=False)

    def two_stage(img):
        r = m_det.predict(img, conf=CONF, iou=NMS_IOU, imgsz=imgsz, verbose=False)[0]
        boxes = [b[:4].tolist() for b in r.boxes.data.cpu().numpy() if valid_box(b[:4])]
        crops = [c for c in (crop_box(img, b) for b in boxes) if c is not None]
        if crops:
            m_cls.predict(crops, verbose=False, imgsz=128)

    def attr(img):
        m_attr.predict(img, conf=CONF, iou=NMS_IOU, imgsz=imgsz, verbose=False)

    return {"split": split, "two_stage": two_stage, "attr": attr}


def cpu_runners(onnx_dir: Path, attr_onnx: Path, imgsz):
    """ONNX Runtime decode, byte-identical to the engine contract (letterbox, 0.25 filter)."""
    import onnxruntime as ort
    from eval_duplicates import End2EndDetector

    def session(name):
        return ort.InferenceSession(str(onnx_dir / name), providers=["CPUExecutionProvider"])

    s_det3, s_det, s_cls = session("det3.onnx"), session("det.onnx"), session("cls.onnx")
    s_attr = ort.InferenceSession(str(attr_onnx), providers=["CPUExecutionProvider"])

    def in_name(s):
        return s.get_inputs()[0].name

    def run(s, img, size, attr=False):
        blob = End2EndDetector.blob(img, size)
        outs = s.run(None, {in_name(s): blob})
        rows = outs[0][0]
        at = outs[1][0] if attr and len(outs) > 1 else None
        keep = [i for i, row in enumerate(rows)
                if row[4] >= CONF and valid_box(row[:4])]
        boxes = End2EndDetector.to_image_coords(
            [rows[i][:4].tolist() for i in keep], img, size)
        return [[boxes[j], float(rows[i][4]),
                 int(at[i].argmax()) if at is not None else int(rows[i][5])]
                for j, i in enumerate(keep)]

    def split(img):
        run(s_det3, img, imgsz)

    def two_stage(img):
        boxes = run(s_det, img, imgsz)
        crops = [c for c in (crop_box(img, b[0]) for b in boxes) if c is not None]
        for c in crops:
            probs = s_cls.run(None, {in_name(s_cls): End2EndDetector.blob(c, 128)})[0]
            int(probs[0].argmax())

    def attr(img):
        run(s_attr, img, imgsz, attr=True)

    return {"split": split, "two_stage": two_stage, "attr": attr}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--det", required=True)
    ap.add_argument("--cls", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--attr", required=True)
    ap.add_argument("--attr-onnx", required=True)
    ap.add_argument("--imgsz", type=int, default=416)
    ap.add_argument("--images", type=int, default=40)
    ap.add_argument("--onnx-dir", required=True, help="where the deployment ONNX files live")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from ultralytics import YOLO

    onnx_dir = Path(args.onnx_dir)
    onnx_dir.mkdir(parents=True, exist_ok=True)
    onnx = {
        "det3": ensure_onnx(args.split, args.imgsz, onnx_dir, "det3"),
        "det": ensure_onnx(args.det, args.imgsz, onnx_dir, "det"),
        "cls": ensure_onnx(args.cls, 128, onnx_dir, "cls"),
    }
    onnx["attr"] = Path(args.attr_onnx)

    sizes = {
        "split": onnx["det3"].stat().st_size,
        "two_stage": onnx["det"].stat().st_size + onnx["cls"].stat().st_size,
        "attr": onnx["attr"].stat().st_size,
    }
    params = {}
    for scheme, w in (("split", args.split), ("two_stage", [args.det, args.cls]),
                      ("attr", args.attr)):
        ws = w if isinstance(w, list) else [w]
        params[scheme] = round(sum(sum(p.numel() for p in YOLO(x).model.parameters())
                                   for x in ws) / 1e6, 2)

    import glob
    imgs = []
    for p in sorted(glob.glob(f"{args.data_root}/images/val/*"))[: args.images]:
        img = cv2.imread(p)
        if img is not None:
            imgs.append(img)

    lat = {}
    for dev, runners in (("gpu_pt", gpu_runners(args.det, args.split, args.attr, args.cls, args.imgsz)),
                         ("cpu_onnx", cpu_runners(onnx_dir, onnx["attr"], args.imgsz))):
        lat[dev] = {k: bench(fn, imgs) for k, fn in runners.items()}
        print(dev, lat[dev], flush=True)

    result = {
        "protocol": {
            "images": len(imgs), "batch": 1, "warmup": 5, "runs": 3,
            "conf": CONF, "imgsz": args.imgsz,
            "gpu": "PyTorch .pt, yolo predict default path (includes NMS for the detector schemes)",
            "cpu": "ONNX Runtime CPUExecutionProvider, one2one no-NMS deployment decode",
            "units": "ms per image, [mean, std]",
        },
        "params_M": params,
        "onnx_size_mb": {k: round(v / 1e6, 2) for k, v in sizes.items()},
        "latency_ms": lat,
    }
    Path(args.out).write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
