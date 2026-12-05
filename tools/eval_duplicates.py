#!/usr/bin/env python3
"""Same-subject duplicate boxes and joint (box + type) metrics vs confidence, two inference paths.

Schemes (same data, same epochs):
- split     bus/car/truck detector; the type is the detected class.
- two-stage standalone pipeline: the single-class detector outputs boxes, each box is
            cropped and sent to a classifier, the classifier's top1 is attached to the box
            (see TwoStage below); detection boxes and metrics come from this pipeline.
- attr      attribute model; the type is the attribute branch's argmax.

Paths:
- one2many + NMS: `yolo predict` default (rectangular letterbox). The attribute model's
  Results carry no attributes, so for that scheme this script runs the predictor
  preprocessing + forward + NMS itself and gathers attribute logits per kept anchor
  (verified box-by-box against predict() before use).
- one2one no NMS: the exported-ONNX deployment path - square letterbox + one2one head.
  The attribute model runs the exported ONNX; the detectors run the .pt with end2end
  fused, the same head the exporter uses (spot-checked against ONNX).

Joint metrics: predictions are greedily matched to GT in confidence order (IoU > 0.5); a
prediction is a true positive only when its box matches AND its type equals the GT type.
recall = TP / n_gt, precision = TP / n_pred, type_acc = TP / matched. A prediction left
unmatched while overlapping some GT with IoU >= 0.5 is a duplicate box; if its predicted
type differs from that GT's type it is a cross-class duplicate.

Usage (patched ultralytics==8.4.225 env):
    python tools/eval_duplicates.py --data-root datasets/vehicle_attr \\
        --det runs/det/weights/best.pt --cls runs/cls/weights/best.pt \\
        --split runs/det3/weights/best.pt --attr runs/attr/weights/best.pt \\
        --attr-onnx export/best.onnx --out duplicates.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

VALUES = ["bus", "car", "truck"]
CONF_MIN = 0.25
NMS_IOU = 0.45


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def valid_box(b):
    return all(math.isfinite(v) for v in b) and b[2] > b[0] and b[3] > b[1]


def load_gt(data_root: Path):
    """val split: name -> (img, [xyxy], [type_idx]); raises if a GT box has no type."""
    gt = {}
    img_dir, lbl_dir = data_root / "images" / "val", data_root / "labels" / "val"
    for lbl in sorted(lbl_dir.glob("*.txt")):
        hits = list(img_dir.glob(lbl.stem + ".*"))
        if not hits:
            continue
        img = cv2.imread(str(hits[0]))
        if img is None:
            continue
        h, w = img.shape[:2]
        boxes, types = [], []
        for line in lbl.read_text().splitlines():
            p = line.split()
            t = int(p[5]) if len(p) > 5 else -1
            if not 0 <= t < len(VALUES):
                raise SystemExit(f"{lbl.name}: box without a type attribute ({line}); "
                                 "this protocol needs typed GT")
            cx, cy, bw, bh = (float(x) for x in p[1:5])
            boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
            types.append(t)
        gt[hits[0].name] = (img, boxes, types)
    return gt


def crop_box(img, box):
    """Detected box -> square crop (10% expand) resized to 128x128; matches the crop the
    classifier was trained on (tools/export pipeline)."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    s = max(x2 - x1, y2 - y1) * 1.1
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    nx1, ny1 = max(0, int(cx - s / 2)), max(0, int(cy - s / 2))
    nx2, ny2 = min(w, int(cx + s / 2)), min(h, int(cy + s / 2))
    c = img[ny1:ny2, nx1:nx2]
    return cv2.resize(c, (128, 128)) if c.size else None


class Classifier:
    """The two-stage classifier head: crop each box, top1 -> VALUES index."""

    def __init__(self, weights):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.idx = {k: VALUES.index(v) for k, v in self.model.names.items()}

    def __call__(self, img, boxes):
        types = [-1] * len(boxes)
        crops, order = [], []
        for i, b in enumerate(boxes):
            c = crop_box(img, b)
            if c is not None:
                crops.append(c)
                order.append(i)
        if crops:
            rs = self.model.predict(crops, verbose=False, imgsz=128)
            for j, r in zip(order, rs):
                types[j] = self.idx[r.probs.top1]
        return types


class TwoStage:
    """两段式独立管线：单类检测器出框 -> 逐框 crop -> 分类器 top1 -> 框带类型。

    one2many + NMS 路径的检测框来自 `predict(nms=True)`（矩形 letterbox）；one2one 路径
    来自检测器的 end2end fuse 前向 + 方形 letterbox（导出 ONNX 同款）。分类器与路径无关。
    """

    def __init__(self, det_weights, cls_weights, det_e2e, imgsz):
        from ultralytics import YOLO
        self.det = YOLO(det_weights)
        self.cls = Classifier(cls_weights)
        self.det_e2e = det_e2e
        self.imgsz = imgsz

    def __call__(self, img, path, conf_min):
        if path == "one2many_nms":
            r = self.det.predict(img, conf=conf_min, iou=NMS_IOU, imgsz=self.imgsz,
                                 verbose=False, nms=True)[0]
            boxes = [[b[:4].tolist(), float(b[4])] for b in r.boxes.data.cpu().numpy()
                     if valid_box(b[:4])]
        else:
            boxes = [[b, c] for b, c, _ in self.det_e2e(img, conf_min) if valid_box(b)]
        types = self.cls(img, [b for b, _ in boxes])
        return [(b, c, t) for (b, c), t in zip(boxes, types)]


class End2EndDetector:
    """one2one 头的 .pt 前向：end2end fuse（导出同款）+ 引擎同款方形 letterbox。

    输出行 [300, 6]（xyxy, conf, cls），conf 过滤在这里做；无 NMS，行即最终框。
    """

    def __init__(self, weights, imgsz):
        from ultralytics import YOLO
        m = YOLO(weights).model
        m.end2end = True
        m.fuse(verbose=False)
        m.eval()
        import torch
        self.torch = torch
        self.m = m
        self.names = m.names
        self.device = next(m.parameters()).device
        self.imgsz = imgsz

    @staticmethod
    def geometry(oh, ow, size):
        """(scale, pad_left, pad_top) of the square letterbox."""
        r = min(size / oh, size / ow, 1.0)
        new_w, new_h = int(round(ow * r)), int(round(oh * r))
        dw, dh = size - new_w, size - new_h
        return r, int(round(dw / 2.0 - 0.1)), int(round(dh / 2.0 - 0.1))

    @classmethod
    def blob(cls, img, size):
        """Square letterbox identical to the C++ engine (BGR cv2 -> RGB/255 NCHW)."""
        oh, ow = img.shape[:2]
        r, pl, pt = cls.geometry(oh, ow, size)
        new_w, new_h = int(round(ow * r)), int(round(oh * r))
        resized = cv2.resize(img, (new_w, new_h))
        pad = np.full((size, size, 3), 114, dtype=np.uint8)
        pad[pt:pt + new_h, pl:pl + new_w] = resized
        return cv2.cvtColor(pad, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(np.float32) / 255.0

    @classmethod
    def to_image_coords(cls, boxes, img, size):
        """Letterbox input coords -> original image coords (inverse of blob; float, clipped)."""
        oh, ow = img.shape[:2]
        r, pl, pt = cls.geometry(oh, ow, size)
        out = []
        for b in boxes:
            out.append([
                min(max((b[0] - pl) / r, 0.0), ow - 1), min(max((b[1] - pt) / r, 0.0), oh - 1),
                min(max((b[2] - pl) / r, 0.0), ow - 1), min(max((b[3] - pt) / r, 0.0), oh - 1)])
        return out

    def __call__(self, img, conf_min, with_attr=False):
        blob = self.blob(img, self.imgsz)
        with self.torch.no_grad():
            out = self.m(self.torch.from_numpy(blob).to(self.device))
        y = out[0] if isinstance(out, (tuple, list)) else out
        preds = out[1] if isinstance(out, (tuple, list)) and len(out) > 1 else None
        rows = y[0].float().cpu().numpy()
        at = None
        if with_attr and preds is not None and isinstance(preds, dict):
            d = preds.get("one2one", preds)
            at = d.get("attr_topk")
            at = at[0].float().cpu().numpy() if at is not None else None
        keep = [i for i, row in enumerate(rows)
                if row[4] >= conf_min and valid_box(row[:4])]
        boxes = self.to_image_coords([rows[i][:4].tolist() for i in keep], img, self.imgsz)
        out_rows = []
        for j, i in enumerate(keep):
            t = int(rows[i][5])
            if with_attr and at is not None:
                t = int(at[i].argmax())  # attr_topk row i aligns with output row i (same topk)
            out_rows.append([boxes[j], float(rows[i][4]), t])
        return out_rows


class AttrOnnx:
    """Attribute scheme, one2one path: the exported ONNX (deployment artifact)."""

    def __init__(self, onnx_path):
        import onnxruntime as ort
        self.sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0]
        self.imgsz = int(self.inp.shape[2])

    def __call__(self, img, conf_min):
        blob = End2EndDetector.blob(img, self.imgsz)
        outs = self.sess.run(None, {self.inp.name: blob})
        rows, attrs = outs[0][0], outs[1][0]
        keep = [i for i, row in enumerate(rows)
                if row[4] >= conf_min and valid_box(row[:4])]
        boxes = End2EndDetector.to_image_coords(
            [rows[i][:4].tolist() for i in keep], img, self.imgsz)
        return [[boxes[j], float(rows[i][4]), int(attrs[i].argmax())]
                for j, i in enumerate(keep)]


class AttrNmsManual:
    """Attribute scheme, one2many + NMS path. `predict()` Results carry no attributes, so:
    predictor preprocessing + forward + NMS(return_idxs) + gather attribute logits per kept
    anchor - the exact alignment the val postprocess uses. Verified against predict().

    NMS 参数与 DetectionPredictor.postprocess 逐一对齐（multi_label 默认 False、nc=0）。
    """

    def __init__(self, weights):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.model.predict(np.zeros((416, 416, 3), np.uint8), imgsz=416, verbose=False)
        self.pred = self.model.predictor

    def __call__(self, img, conf_min, iou_thr=NMS_IOU):
        import torch
        from ultralytics.utils import ops
        from ultralytics.utils.nms import non_max_suppression
        t = self.pred.preprocess([img.copy()])
        with torch.no_grad():
            out = self.pred.model(t)
        y, preds = out[0], out[1]
        attrs = preds.get("attr") if isinstance(preds, dict) else None
        if attrs is None and isinstance(preds, dict) and "one2many" in preds:
            attrs = preds["one2many"].get("attr")
        outputs, keepi = non_max_suppression(
            y, conf_min, iou_thr, None, False, max_det=300, nc=0, return_idxs=True)
        x = outputs[0]
        if not len(x):
            return []
        # construct_results 同款：letterbox 坐标 -> 原图坐标
        scaled = ops.scale_boxes(tuple(t.shape[2:]), x[:, :4], img.shape[:2])
        results = []
        for i in range(len(x)):
            box = scaled[i].tolist()
            t_idx = -1
            if attrs is not None and valid_box(box):
                logits = attrs[str(int(x[i, 5]))][0, :, int(keepi[0][i])]
                t_idx = int(logits.argmax())
            results.append([box, float(x[i, 4]), t_idx])
        return results


def evaluate(preds_by_img, gt, conf):
    n_gt = n_pred = n_tp = n_matched = duplicates = cross = 0
    for name, preds_all in preds_by_img.items():
        _, boxes, types = gt[name]
        n_gt += len(boxes)
        preds = sorted((p for p in preds_all if p[1] >= conf), key=lambda p: -p[1])
        n_pred += len(preds)
        used = {}
        for box, _, t_pred in preds:
            best, best_iou = None, 0.5
            for gi, g in enumerate(boxes):
                if gi in used:
                    continue
                v = iou(box, g)
                if v > best_iou:
                    best, best_iou = gi, v
            if best is None:
                if boxes and any(iou(box, g) >= 0.5 for g in boxes):
                    duplicates += 1
                    gi = max(range(len(boxes)), key=lambda j: iou(box, boxes[j]))
                    if types[gi] != t_pred:
                        cross += 1
                continue
            used[best] = t_pred
            n_matched += 1
            if t_pred == types[best]:
                n_tp += 1
    return {"duplicates": duplicates, "duplicates_cross_class": cross,
            "recall": round(n_tp / n_gt * 100, 1) if n_gt else 0.0,
            "precision": round(n_tp / n_pred * 100, 1) if n_pred else 0.0,
            "type_acc": round(n_tp / n_matched, 3) if n_matched else 0.0,
            "n_pred": n_pred, "n_matched": n_matched, "n_tp": n_tp}


def sort_desc(preds):
    return sorted(preds, key=lambda p: -p[1])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-root", required=True, help="dataset root with images/val + labels/val")
    ap.add_argument("--det", required=True, help="single-class detector (two-stage's detector)")
    ap.add_argument("--cls", required=True, help="two-stage classifier (cropped-box top1)")
    ap.add_argument("--split", required=True, help="class-split detector")
    ap.add_argument("--attr", required=True, help="attribute model .pt (one2many manual path)")
    ap.add_argument("--attr-onnx", required=True, help="attribute model exported ONNX (one2one path)")
    ap.add_argument("--thresholds", default="0.25,0.30,0.35,0.40,0.45,0.50")
    ap.add_argument("--imgsz", type=int, default=416)
    ap.add_argument("--max-images", type=int, default=0, help="0 = all val images")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    thresholds = [float(x) for x in args.thresholds.split(",")]
    conf_min = min(thresholds)

    gt = load_gt(Path(args.data_root))
    if args.max_images:
        gt = dict(list(gt.items())[: args.max_images])
    names = list(gt)
    print(f"val images: {len(gt)}, n_gt: {sum(len(b) for _, b, _ in gt.values())}", flush=True)

    det_e2e = End2EndDetector(args.det, args.imgsz)
    det3_e2e = End2EndDetector(args.split, args.imgsz)
    attr_onnx = AttrOnnx(args.attr_onnx)
    attr_manual = AttrNmsManual(args.attr)
    two_stage = TwoStage(args.det, args.cls, det_e2e, args.imgsz)
    from ultralytics import YOLO
    det3_pt = YOLO(args.split)
    attr_pt = attr_manual.model

    # --- check 1: manual attribute NMS path == predict() box-by-box ---
    bad = total = 0
    for name in names[:50]:
        r = attr_pt.predict(gt[name][0], conf=conf_min, iou=NMS_IOU, imgsz=args.imgsz,
                            verbose=False, nms=True)[0]
        native = sort_desc([[b[:4].tolist(), float(b[4]), int(b[5])]
                            for b in r.boxes.data.cpu().numpy() if valid_box(b[:4])])
        mine = sort_desc(attr_manual(gt[name][0], conf_min))
        total += len(native)
        ok = len(native) == len(mine) and all(
            abs(a[1] - b[1]) <= 1e-4 and max(abs(x - y) for x, y in zip(a[0], b[0])) <= 1e-2
            for a, b in zip(native, mine))
        bad += not ok
    check_manual = {"images": 50, "mismatched_images": bad, "boxes": total}
    print(f"check attr-manual vs predict: {50 - bad}/50 images OK ({total} boxes)", flush=True)
    if bad:
        raise SystemExit("manual attribute NMS path does not match predict(); aborting")

    # --- check 2: attribute .pt end2end forward == exported ONNX (cross-export boundary) ---
    attr_pt_e2e = End2EndDetector(args.attr, args.imgsz)
    bad = 0
    for name in names[:20]:
        r_pt = attr_pt_e2e(gt[name][0], conf_min, with_attr=True)
        r_ox = attr_onnx(gt[name][0], conf_min)
        ok = len(r_pt) == len(r_ox) and all(
            abs(a[1] - b[1]) <= 1e-2 and max(abs(x - y) for x, y in zip(a[0], b[0])) <= 1.0
            and a[2] == b[2]
            for a, b in zip(sort_desc(r_pt), sort_desc(r_ox)))
        bad += not ok
    check_export = {"images": 20, "mismatched_images": bad}
    print(f"check attr .pt-vs-ONNX (one2one): {20 - bad}/20 images OK", flush=True)
    if bad:
        raise SystemExit(".pt end2end forward disagrees with the exported ONNX; aborting")

    # --- collect: one inference per scheme x path at the lowest threshold ---
    raw = {}
    for i, name in enumerate(names):
        img = gt[name][0]
        r = det3_pt.predict(img, conf=conf_min, iou=NMS_IOU, imgsz=args.imgsz,
                            verbose=False, nms=True)[0]
        raw.setdefault("one2many_nms/split", {})[name] = [
            [b[:4].tolist(), float(b[4]), VALUES.index(det3_pt.names[int(b[5])])]
            for b in r.boxes.data.cpu().numpy() if valid_box(b[:4])]
        raw.setdefault("one2many_nms/two_stage", {})[name] = two_stage(img, "one2many_nms", conf_min)
        raw.setdefault("one2many_nms/attr", {})[name] = attr_manual(img, conf_min)
        raw.setdefault("one2one/split", {})[name] = [
            [b, c, VALUES.index(det3_e2e.names[cl])] for b, c, cl in det3_e2e(img, conf_min)]
        raw.setdefault("one2one/two_stage", {})[name] = two_stage(img, "one2one", conf_min)
        raw.setdefault("one2one/attr", {})[name] = attr_onnx(img, conf_min)
        if (i + 1) % 100 == 0:
            print(f"collected {i + 1}/{len(names)}", flush=True)

    # --- check 3: offline thresholding == direct inference at a higher threshold ---
    check_conf = thresholds[len(thresholds) // 2]
    check = {}
    for run in raw:
        direct_fn = {
            "one2many_nms/split": lambda im: [
                [b[:4].tolist(), float(b[4]), VALUES.index(det3_pt.names[int(b[5])])]
                for b in det3_pt.predict(im, conf=check_conf, iou=NMS_IOU, imgsz=args.imgsz,
                                         verbose=False, nms=True)[0].boxes.data.cpu().numpy()
                if valid_box(b[:4])],
            "one2many_nms/two_stage": lambda im: two_stage(im, "one2many_nms", check_conf),
            "one2many_nms/attr": lambda im: attr_manual(im, check_conf),
            "one2one/split": lambda im: [
                [b, c, VALUES.index(det3_e2e.names[cl])] for b, c, cl in det3_e2e(im, check_conf)],
            "one2one/two_stage": lambda im: two_stage(im, "one2one", check_conf),
            "one2one/attr": lambda im: attr_onnx(im, check_conf),
        }[run]
        bad = 0
        for name in names[:40]:
            direct = sort_desc(direct_fn(gt[name][0]))
            offline = sort_desc([p for p in raw[run][name] if p[1] >= check_conf])
            ok = len(direct) == len(offline) and all(
                abs(a[1] - b[1]) <= 1e-4 and max(abs(x - y) for x, y in zip(a[0], b[0])) <= 1e-2
                and a[2] == b[2]
                for a, b in zip(direct, offline))
            bad += not ok
        check[run] = {"conf": check_conf, "images": 40, "mismatched_images": bad}
    print("offline threshold check:", "PASS" if all(v["mismatched_images"] == 0 for v in check.values())
          else "FAIL", flush=True)

    result = {
        "protocol": {
            "schemes": ["split", "two_stage", "attr"],
            "paths": {
                "one2many_nms": "yolo predict default, rectangular letterbox, class-agnostic off",
                "one2one": "square letterbox + one2one head, no NMS (exported-ONNX deployment path)",
            },
            "metrics": "joint: box matched (IoU>0.5, conf-desc greedy) AND type correct = TP",
            "thresholds": thresholds,
            "nms_iou": NMS_IOU,
            "imgsz": args.imgsz,
            "match_iou": 0.5,
        },
        "n_images": len(gt),
        "n_gt": sum(len(b) for _, b, _ in gt.values()),
        "checks": {
            "attr_manual_vs_predict": check_manual,
            "attr_pt_vs_onnx_one2one": check_export,
            "offline_threshold": check,
        },
        "cells": {run: {str(t): evaluate(preds, gt, t) for t in thresholds} for run, preds in raw.items()},
    }
    Path(args.out).write_text(json.dumps(result, indent=1), encoding="utf-8")
    for run, cells in result["cells"].items():
        print(run, {t: (c["duplicates"], c["recall"], c["precision"], c["type_acc"])
                    for t, c in cells.items()})


if __name__ == "__main__":
    main()
