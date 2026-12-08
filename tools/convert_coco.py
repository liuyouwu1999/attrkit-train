#!/usr/bin/env python3
"""COCO 2017 → attrkit 车辆属性数据集（car/bus/truck → vehicle + type 属性）。

把 COCO 80 类中的车辆子类合并为单一类目 vehicle，原类别名转为逐实例属性 type。
属性标签完全来源于 COCO 原类别标注，零人工属性标注；crowd 框（iscrowd=1）剔除。

用法:
    python tools/convert_coco.py --coco-root ~/data/coco2017 \
        --out datasets/vehicle_attr --max-train 15000

输出结构与 examples/vehicle-attr.yaml 的属性声明一致：
    images/{train,val}  labels/{train,val}  data.yaml
标签行格式: `0 cx cy w h value_idx`（value_idx 按 --values 顺序）。
--with-segments 时输出多边形行: `0 x1 y1 ... xn yn value_idx`（归一化坐标；
每实例取 COCO segmentation 中面积最大的单个多边形，RLE 或缺失的实例丢弃）。
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path


def find_instances_json(split_dir: Path) -> Path:
    hits = sorted((split_dir / "annotations").glob("instances*.json"))
    if not hits:
        raise SystemExit(f"[ERR] no instances*.json under {split_dir}/annotations")
    return hits[0]


def _largest_polygon(segmentation) -> list[float] | None:
    """取 segmentation 里面积最大的单个多边形；RLE(dict) 或点数不足的返回 None。

    至少 4 个点（8 个坐标），保证标签行宽超过检测行宽（5+Dc），不会被
    ultralytics 的行解析误判成检测行。
    """
    if not isinstance(segmentation, list):
        return None  # RLE
    best, best_area = None, 0.0
    for poly in segmentation:
        if len(poly) < 8:
            continue
        xs, ys = poly[0::2], poly[1::2]
        area = 0.0
        for i in range(len(xs)):
            j = (i + 1) % len(xs)
            area += xs[i] * ys[j] - xs[j] * ys[i]
        area = abs(area) / 2.0
        if area > best_area:
            best, best_area = poly, area
    return best


def load_targets(
    json_path: Path, class_to_value: dict[str, int], with_segments: bool = False
) -> tuple[dict[int, dict], Counter]:
    """返回 (image_id -> {file_name, boxes[, segs]}, seg_stats)，仅含目标类且非 crowd。

    with_segments=True 时每实例附带归一化多边形坐标（无多边形记 None）；
    seg_stats 按实例计数：polygon / rle_only / no_seg / multipart。
    """
    stats: Counter = Counter()
    data = json.loads(json_path.read_text())
    cat_names = {c["id"]: c["name"] for c in data["categories"]}
    keep_cats = {cid: class_to_value[name] for cid, name in cat_names.items() if name in class_to_value}
    anns_by_img: dict[int, list] = defaultdict(list)
    for ann in data["annotations"]:
        if ann["category_id"] in keep_cats and not ann.get("iscrowd", 0):
            anns_by_img[ann["image_id"]].append(ann)
    imgs = {im["id"]: im for im in data["images"] if im["id"] in anns_by_img}
    out: dict[int, dict] = {}
    for img_id, im in imgs.items():
        W, H = float(im["width"]), float(im["height"])
        boxes, segs = [], []
        for ann in anns_by_img[img_id]:
            x, y, bw, bh = ann["bbox"]
            cx, cy = (x + bw / 2) / W, (y + bh / 2) / H
            boxes.append((cx, cy, bw / W, bh / H, keep_cats[ann["category_id"]]))
            if with_segments:
                raw = ann.get("segmentation")
                poly = _largest_polygon(raw)
                if poly is None:
                    segs.append(None)
                    stats["rle_only" if isinstance(raw, dict) else "no_seg"] += 1
                else:
                    if len(poly) % 2:
                        poly = poly[:-1]  # 奇数坐标截尾，防御性处理
                    coords = [
                        min(max(v / (W if i % 2 == 0 else H), 0.0), 1.0)
                        for i, v in enumerate(poly)
                    ]
                    segs.append(coords)
                    stats["polygon"] += 1
                    if isinstance(raw, list) and len(raw) > 1:
                        stats["multipart"] += 1
        entry: dict = {"file_name": im["file_name"], "boxes": boxes}
        if with_segments:
            entry["segs"] = segs
        out[img_id] = entry
    return out, stats


def find_image_dir(split_dir: Path, file_name: str) -> Path:
    """标注 json 的 file_name 可能带子目录前缀也可能不带（不同 repack 不一致），自动探测。"""
    if (split_dir / file_name).exists():
        return split_dir
    name = Path(file_name).name
    for sub in sorted(p for p in split_dir.iterdir() if p.is_dir()):
        if (sub / name).exists():
            return sub
    raise SystemExit(f"[ERR] cannot locate image {file_name} under {split_dir}")


def write_split(
    entries: dict[int, dict], split_dir: Path, out_root: Path, split: str, link: bool,
    with_segments: bool = False,
) -> None:
    (out_root / "images" / split).mkdir(parents=True, exist_ok=True)
    (out_root / "labels" / split).mkdir(parents=True, exist_ok=True)
    img_dir = find_image_dir(split_dir, next(iter(entries.values()))["file_name"])
    dropped = 0
    for img_id, e in entries.items():
        name = Path(e["file_name"]).name
        src = img_dir / name
        if not src.exists():
            raise SystemExit(f"[ERR] missing source image: {src}")
        if with_segments:
            rows = []
            for (_cx, _cy, _bw, _bh, v), seg in zip(e["boxes"], e["segs"]):
                if seg is None:
                    continue  # 无多边形的实例丢弃
                pts = " ".join(f"{c:.6f}" for c in seg)
                rows.append(f"0 {pts} {v}")
            if not rows:
                dropped += 1  # 该图全部实例都无多边形：整图丢弃
                continue
        else:
            rows = [f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f} {v}" for cx, cy, bw, bh, v in e["boxes"]]
        dst_img = out_root / "images" / split / name
        if dst_img.is_symlink() or dst_img.exists():
            dst_img.unlink()
        if link:
            dst_img.symlink_to(src.resolve())
        else:
            shutil.copy2(src, dst_img)
        (out_root / "labels" / split / (Path(name).stem + ".txt")).write_text("\n".join(rows))
    if dropped:
        print(f"{split}: dropped {dropped} images without any polygon instance")


def assert_no_broken_links(out_root: Path) -> None:
    broken = 0
    for split in ("train", "val"):
        for p in (out_root / "images" / split).iterdir():
            if p.is_symlink() and not p.exists():
                broken += 1
    if broken:
        raise SystemExit(f"[ERR] {broken} broken image links — refusing to continue")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--coco-root", required=True, help="COCO2017 根目录（含 train/val 两个 split 目录）")
    ap.add_argument("--train-dir", default="COCO2017train")
    ap.add_argument("--val-dir", default="COCO2017val")
    ap.add_argument("--out", required=True)
    ap.add_argument("--classes", default="car,bus,truck", help="参与合并的 COCO 类别")
    ap.add_argument("--merged-name", default="vehicle")
    ap.add_argument("--attr-name", default="type")
    ap.add_argument("--values", default="bus,car,truck", help="属性值顺序（决定输出张量布局）")
    ap.add_argument("--max-train", type=int, default=15000,
                    help="训练子集上限：含稀有类的图全保留，其余按种子抽样补足")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--copy", action="store_true", help="复制图像（默认符号链接）")
    ap.add_argument("--with-segments", action="store_true",
                    help="输出多边形标签（seg 行 + 属性列），数据来源 COCO segmentation")
    args = ap.parse_args()

    values = [v.strip() for v in args.values.split(",")]
    class_to_value = {c.strip(): values.index(c.strip()) for c in args.classes.split(",")}
    missing = [c for c in class_to_value if c not in values]
    if missing:
        raise SystemExit(f"[ERR] classes {missing} not listed in --values {values}")

    root = Path(args.coco_root)
    out = Path(args.out)
    link = not args.copy

    train, train_seg = load_targets(find_instances_json(root / args.train_dir), class_to_value, args.with_segments)
    val, val_seg = load_targets(find_instances_json(root / args.val_dir), class_to_value, args.with_segments)

    # 训练子集：含稀有属性值（非首个值）的图全保留，其余抽样补足到 max-train
    rng = random.Random(args.seed)
    rare = {i for i, e in train.items() if any(b[4] != 0 for b in e["boxes"])}
    common = sorted(set(train) - rare)
    n_fill = max(0, args.max_train - len(rare))
    keep_train = rare | set(rng.sample(common, min(n_fill, len(common))))
    train = {i: train[i] for i in keep_train}

    write_split(train, root / args.train_dir, out, "train", link, args.with_segments)
    write_split(val, root / args.val_dir, out, "val", link, args.with_segments)
    assert_no_broken_links(out)

    yaml = (
        f"path: {out.resolve()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "nc: 1\n"
        f"names: {{0: {args.merged_name}}}\n"
        "attributes:\n"
        f"  0:\n    {args.attr_name}: [{', '.join(values)}]\n"
    )
    (out / "data.yaml").write_text(yaml)

    # 找同时含全部属性值的 val 图，作 sample.jpg 候选
    full = [i for i, e in val.items() if {b[4] for b in e["boxes"]} >= set(range(len(values)))]
    (out / "sample_candidates.txt").write_text(
        "\n".join(val[i]["file_name"] for i in sorted(full)) + "\n")

    for split, entries in (("train", train), ("val", val)):
        boxes = Counter(v for e in entries.values() for *_, v in e["boxes"])
        dist = {values[k]: boxes.get(k, 0) for k in range(len(values))}
        print(f"{split}: {len(entries)} images, {sum(boxes.values())} boxes, {dist}")
    if args.with_segments:
        for split, st in (("train", train_seg), ("val", val_seg)):
            total = sum(st[k] for k in ("polygon", "rle_only", "no_seg"))
            cov = st["polygon"] / total * 100 if total else 0.0
            print(f"{split} seg coverage: {st['polygon']}/{total} instances ({cov:.1f}%)"
                  f", multipart={st['multipart']}, rle_only={st['rle_only']}")
    print(f"sample candidates (all {len(values)} values present in val): {len(full)}")


if __name__ == "__main__":
    main()
