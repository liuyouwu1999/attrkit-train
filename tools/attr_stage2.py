#!/usr/bin/env python3
"""属性头第二阶段自动化：对已训好的检测/分割模型，自动完成「裁块特征抽取 →
离线训属性头 → 权重移植 → 保存最终模型 → 自评 →（可选）导出 ONNX」。

用法（在打过 attrkit 补丁的 ultralytics 环境里）:
    python tools/attr_stage2.py --weights runs/xxx/weights/best.pt \
        --data datasets/xxx/data.yaml --imgsz 416 \
        [--roi-level -1] [--epochs 120] [--lr 1e-3] [--out final.pt] [--export-onnx]

原理：主体训练完成后特征已定型；属性头（RoI 裁块头）从冻结特征上按 GT 框
（每边外扩 ROI_PAD，与部署 roi_pool 完全一致）裁块，作为独立分类器离线训练
（类平衡 CE），再把训好的权重装回模型。域内联合训练会丢掉这个解，
离线训头 + 移植是可靠路径，且头训练只需几分钟。

检测/分割模型都支持（按权重里的头类型自动识别）。

离线训头（而非域内联合训练）是刻意设计：联合训练时属性头的梯度被其他任务
摊薄，稀有取值（如少数类车型）的解会在训练后期丢失；冻结主体、离线训头
再把权重装回，稀有取值的解得以保留，且头训练只需几分钟。
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

IMG_MIN = 1e-3  # 与模型侧 roi_align_export 的退化框钳位一致


def letterbox(img, imgsz):
    oh, ow = img.shape[:2]
    r = min(imgsz / oh, imgsz / ow, 1.0)
    new_w, new_h = int(round(ow * r)), int(round(oh * r))
    pad_left = int(round((imgsz - new_w) / 2.0 - 0.1))
    pad_top = int(round((imgsz - new_h) / 2.0 - 0.1))
    resized = cv2.resize(img, (new_w, new_h))
    pad = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
    pad[pad_top:pad_top + new_h, pad_left:pad_left + new_w] = resized
    blob = cv2.cvtColor(pad, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    return blob, (r, pad_left, pad_top, ow, oh)


def load_data_config(data_yaml):
    """data.yaml → (image_dir, label_dir, attr_dims {cls: [dim/group]})，训练/验证各一套。"""
    import yaml

    cfg = yaml.safe_load(Path(data_yaml).read_text())
    root = Path(cfg.get("path") or Path(data_yaml).parent)
    if not root.is_absolute():
        root = (Path(data_yaml).parent / root).resolve()
    splits = {}
    for split in ("train", "val"):
        p = Path(cfg[split])
        if not p.is_absolute():
            p = root / p
        label_dir = Path(str(p).replace("/images/", "/labels/"))
        if not label_dir.is_dir():
            raise FileNotFoundError(
                f"标签目录不存在: {label_dir}（当前按 images/ → labels/ 约定推导；"
                f"如目录名不同请调整 data.yaml 的 {split} 路径）")
        splits[split] = (Path(p), label_dir)
    attr_dims = {}
    for cls_id, groups in (cfg.get("attributes") or {}).items():
        attr_dims[int(cls_id)] = [len(v) for v in groups.values()]
    return splits, attr_dims


def parse_labels(label_file, n_attr):
    """标签行 → [(cls, 归一化 xyxy, attr 值列表)]。兼容检测行(4 坐标)与分割行(多边形)。"""
    items = []
    for line in Path(label_file).read_text().strip().splitlines():
        tok = line.split()
        if len(tok) < 1 + 4 + n_attr:
            continue
        cls = int(float(tok[0]))
        body = tok[1:-n_attr]
        attrs = [int(float(v)) for v in tok[-n_attr:]]
        if len(body) == 4:
            cx, cy, w, h = (float(v) for v in body)
            box = [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]
        else:
            xs = [float(v) for v in body[0::2]]
            ys = [float(v) for v in body[1::2]]
            box = [min(xs), min(ys), max(xs), max(ys)]
        items.append((cls, box, attrs))
    return items


def pool_crops(feat_list, boxes, stride_list, size, pad):
    """逐 GT 框裁块（外扩 pad），多层时沿通道拼接。feat (1,C,H,W)，boxes (N,4) 像素 xyxy。"""
    import torch
    import torch.nn.functional as F

    c, h, w = feat_list[0].shape[1:]
    n = boxes.shape[0]
    ratio, s = 2, size
    ss = size * ratio
    t = (torch.arange(ss, device=feat_list[0].device, dtype=feat_list[0].dtype) + 0.5) / ss
    gx_n, gy_n = torch.meshgrid(t, t, indexing="xy")
    x0, y0, x1, y1 = boxes.unbind(-1)
    px_pad = (x1 - x0).clamp(min=IMG_MIN) * pad
    py_pad = (y1 - y0).clamp(min=IMG_MIN) * pad
    x0, y0 = (x0 - px_pad).clamp(min=0), (y0 - py_pad).clamp(min=0)
    x1, y1 = x1 + px_pad, y1 + py_pad
    rw, rh = (x1 - x0).clamp(min=IMG_MIN), (y1 - y0).clamp(min=IMG_MIN)
    outs = []
    for f, stride in zip(feat_list, stride_list):
        scale = 1.0 / float(stride)
        px = (x0 * scale).view(n, 1, 1, 1) + gx_n.view(1, 1, ss, ss) * (rw * scale).view(n, 1, 1, 1) - 0.5
        py = (y0 * scale).view(n, 1, 1, 1) + gy_n.view(1, 1, ss, ss) * (rh * scale).view(n, 1, 1, 1) - 0.5
        gx = px / max(f.shape[3] - 1, 1) * 2 - 1  # x 按宽归一
        gy = py / max(f.shape[2] - 1, 1) * 2 - 1  # y 按高归一
        grid = torch.stack([gx, gy], -1).view(1, n * ss, ss, 2)
        sampled = F.grid_sample(f, grid, mode="bilinear", align_corners=True)
        cc = f.shape[1]
        pooled = sampled.view(cc, n, size, ratio, size, ratio).mean((3, 5))
        outs.append(pooled.permute(1, 0, 2, 3).contiguous())
    return torch.cat(outs, 1) if len(outs) > 1 else outs[0]


def dump_crops(model, head, splits, attr_dims, imgsz, split, n_max):
    """遍历 split 图片，一次性裁出全部属性实例的特征块。返回 (crops f16 cpu, cls, attrs)。"""
    import torch

    dev = next(model.parameters()).device
    stride_list = [float(s) for s in head.stride]
    captured = {}
    handle = model.model[-1].register_forward_pre_hook(lambda m, a: captured.update(x=a[0]))
    crops, clss, attrs_list = [], [], []
    img_dir, label_dir = splits[split]
    files = sorted(label_dir.glob("*.txt"))
    if not files:
        raise RuntimeError(f"标签目录没有 *.txt: {label_dir}")
    n_done = 0
    n_missing = 0
    with torch.no_grad():
        for lf in files:
            img_path = None
            for ext in (".jpg", ".png", ".jpeg", ".bmp", ".webp"):
                cand = img_dir / (lf.stem + ext)
                if cand.exists():
                    img_path = str(cand)
                    break
            img = cv2.imread(img_path) if img_path else None
            if img is None:
                n_missing += 1
                continue
            blob, (r, pad_left, pad_top, ow, oh) = letterbox(img, imgsz)
            model(torch.from_numpy(blob).to(dev))
            feats = captured["x"]
            gts = parse_labels(lf, n_max)
            boxes, labels = [], []
            for cls, box_norm, attrs in gts:
                if cls not in attr_dims or all(v < 0 for v in attrs):
                    continue
                x1, y1, x2, y2 = box_norm
                boxes.append([x1 * ow * r + pad_left, y1 * oh * r + pad_top,
                              x2 * ow * r + pad_left, y2 * oh * r + pad_top])
                labels.append((cls, attrs))
            if not boxes:
                continue
            bt = torch.tensor(boxes, device=feats[0].device, dtype=feats[0].dtype)
            if head.roi_level < 0:
                feats_in, strides_in = feats, stride_list
            else:
                feats_in = [feats[head.roi_level]]
                strides_in = [stride_list[head.roi_level]]
            pooled = pool_crops(feats_in, bt, strides_in, head.roi_size, getattr(head, "roi_pad", 0.1))
            crops.append(pooled.cpu().to(torch.float16))
            clss.extend(l[0] for l in labels)
            attrs_list.extend(l[1] for l in labels)
            n_done += 1
            if n_done % 3000 == 0:
                print(f"  [{split}] {n_done}/{len(files)} images")
    handle.remove()
    if n_missing:
        print(f"  [{split}] 警告: {n_missing} 张图片缺失或读取失败，已跳过")
    if not crops:
        raise RuntimeError(f"[{split}] 没有收集到任何属性实例（0 张有效图），请检查图片/标签路径与属性配置")
    return torch.cat(crops), clss, attrs_list


def build_head(head, attr_dim):
    """按头当前 roi_level 构造与模型逐层同构的离线头（直接复用模型侧类）。"""
    if head.roi_level < 0:
        return type(head.roi_head)(list(head.ch), attr_dim, head.roi_size)
    return type(head.roi_head)(int(head.ch[head.roi_level]), attr_dim, head.roi_size)


def train_head(head, crops, clss, attrs_list, attr_dims, epochs, lr, dev):
    """类平衡 CE 离线训头。crops (N, Ctot, S, S) f16。

    损失按类分组、组内按取值频率做 sqrt 逆频率加权（稀有取值权重高）；
    类间共享同一组权重槽（模型头本来就按 max_attr_dim 共享输出切片）。
    """
    import torch
    import torch.nn.functional as F

    x = crops  # f16 留在 CPU，训练时按 batch 搬运，十万级实例不吃显存
    cls_t = torch.tensor(clss, device=dev)
    max_attrs = max(len(a) for a in attrs_list)
    attr_t = torch.full((len(attrs_list), max_attrs), -1, dtype=torch.long, device=dev)
    for i, a in enumerate(attrs_list):
        attr_t[i, :len(a)] = torch.tensor(a)

    attr_dim = head.max_attr_dim
    expect = max((sum(d) for d in attr_dims.values()), default=0)
    assert attr_dim == expect, f"attr_dim 不一致: 模型头 {attr_dim} vs data.yaml {expect}（checkpoint 与 data.yaml 漂移?）"
    net = build_head(head, attr_dim).to(dev).train()

    n_groups = max(len(d) for d in attr_dims.values())
    group_weights = []
    for gi in range(n_groups):
        counts = torch.zeros(max(d[gi] for d in attr_dims.values() if len(d) > gi), device=dev)
        for ci, dims in attr_dims.items():
            if gi >= len(dims):
                continue
            m = (cls_t == ci) & (attr_t[:, gi] >= 0) & (attr_t[:, gi] < dims[gi])
            counts[:dims[gi]] += torch.bincount(attr_t[m, gi].clamp(min=0), minlength=dims[gi])[:dims[gi]]
        w = (counts.max() / counts.clamp(min=1)).sqrt()
        w = torch.where(counts > 0, w, torch.ones_like(w))  # 全零取值守卫，避免 NaN
        if w.sum() > 0:
            w = w / w.mean()
        group_weights.append(w.to(dev))

    opt = torch.optim.Adam(net.parameters(), lr=lr)
    g = torch.Generator().manual_seed(0)
    n = x.shape[0]
    print(f"  head params: {sum(p.numel() for p in net.parameters()):,} | samples: {n}")
    for ep in range(epochs):
        perm = torch.randperm(n, generator=g)
        tot = 0.0
        for i in range(0, n, 512):
            idx = perm[i:i + 512]
            logits = net(x[idx].to(dev).float())
            loss = 0.0
            # 与模型侧 _calculate_attribute_loss 同构: 每个类从 offset 0 起按组累加
            for ci, dims in attr_dims.items():
                m = cls_t[idx] == ci
                if not m.any():
                    continue
                off = 0
                for gi, dim in enumerate(dims):
                    gv = attr_t[idx][:, gi]
                    keep = m & (gv >= 0) & (gv < dim)
                    if keep.any():
                        loss = loss + F.cross_entropy(
                            logits[keep, off:off + dim], gv[keep], weight=group_weights[gi])
                    off += dim
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss)
        if (ep + 1) % 20 == 0 or ep == 0:
            print(f"  epoch {ep + 1}/{epochs}  loss {tot:.2f}")
    net.eval()
    return net


def transplant(model, head, net):
    head.roi_head.load_state_dict(net.state_dict())
    model.eval()


def quick_eval(weights, splits, attr_dims, imgsz, n_max):
    """部署协议自评：模型检测 + IoU>=0.5 同类匹配 + 属性 argmax 对比 GT。

    粗自评：贪心匹配不摘除已用预测，准确率略偏乐观；属性取第一组（多组场景
    以独立评估为准）。
    """
    import torch
    from ultralytics import YOLO

    model = YOLO(weights).model
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(dev)
    model.end2end = True
    model.eval()
    dev = next(model.parameters()).device
    conf, iou_thr = 0.25, 0.5
    img_dir, label_dir = splits["val"]
    ok = {}
    tot = {}
    with torch.no_grad():
        for lf in sorted(label_dir.glob("*.txt")):
            img = cv2.imread(str(img_dir / (lf.stem + ".jpg")))
            if img is None:
                continue
            blob, (r, pad_left, pad_top, ow, oh) = letterbox(img, imgsz)
            y, preds = model(torch.from_numpy(blob).to(dev))
            o2o = preds["one2one"] if isinstance(preds, dict) and "one2one" in preds else preds
            attr = o2o.get("attr_topk")
            rows = y[0].cpu().numpy()
            preds_in = []
            if attr is not None:
                ar = attr[0].cpu().numpy()
                for i in range(rows.shape[0]):
                    if rows[i][4] >= conf:
                        d0 = next(iter(attr_dims.values()))[0] if attr_dims else None
                        sl = ar[i][:d0] if d0 else ar[i]  # 只在第一组内 argmax，与下方 gi=0 对齐
                        preds_in.append((rows[i][:4].tolist(), int(rows[i][5]), int(sl.argmax())))
            for cls, box_norm, attrs in parse_labels(lf, n_max):
                gi = 0  # 自评只报第一组（与 vehicle 数据一致；多组场景看导出后评估）
                gt_attr = attrs[gi] if gi < len(attrs) else -1
                if gt_attr < 0:
                    continue
                x1, y1, x2, y2 = box_norm
                gx = [x1 * ow * r + pad_left, y1 * oh * r + pad_top,
                      x2 * ow * r + pad_left, y2 * oh * r + pad_top]
                best_iou, best_pred = 0.0, None
                for pb, pc, pa in preds_in:
                    if pc != cls:
                        continue
                    ix = max(0.0, min(gx[2], pb[2]) - max(gx[0], pb[0]))
                    iy = max(0.0, min(gx[3], pb[3]) - max(gx[1], pb[1]))
                    inter = ix * iy
                    ua = (gx[2] - gx[0]) * (gx[3] - gx[1]) + (pb[2] - pb[0]) * (pb[3] - pb[1]) - inter
                    v = inter / ua if ua > 0 else 0.0
                    if v > best_iou:
                        best_iou, best_pred = v, pa
                if best_pred is None or best_iou < iou_thr:
                    continue
                key = (cls, gt_attr)
                tot[key] = tot.get(key, 0) + 1
                ok[key] = ok.get(key, 0) + int(best_pred == gt_attr)
    names = {0: "class0", 1: "class1", 2: "class2"}
    n_ok, n_all = 0, 0
    for (cls, gv) in sorted(tot):
        acc = ok[(cls, gv)] / tot[(cls, gv)] * 100
        print(f"  cls {cls} 值 {gv}: {ok[(cls, gv)]}/{tot[(cls, gv)]} = {acc:.1f}%")
        n_ok += ok[(cls, gv)]
        n_all += tot[(cls, gv)]
    print(f"  总体 top-1: {n_ok}/{n_all} = {n_ok / max(n_all, 1) * 100:.2f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--imgsz", type=int, default=416)
    ap.add_argument("--roi-level", type=int, default=-1, help="-1 = 全部 FPN 层（多层塔）")
    ap.add_argument("--roi-size", type=int, default=7)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default=None, help="最终模型输出路径（缺省 weights 同目录 <stem>_attr.pt）")
    ap.add_argument("--export-onnx", action="store_true")
    args = ap.parse_args()

    import torch
    from ultralytics import YOLO

    model = YOLO(args.weights).model
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(dev)
    head = model.model[-1]
    head.attr_mode_req = "roi"
    head.attr_roi_level = args.roi_level
    head.attr_roi_size = args.roi_size
    changed = head.apply_attribute_config(getattr(head, "attributes"))
    print(f"head: {type(head).__name__} -> roi (rebuilt={changed}, level={args.roi_level}, "
          f"multi={head.roi_level < 0})")

    splits, attr_dims = load_data_config(args.data)
    n_max = max((len(d) for d in attr_dims.values()), default=1)  # 属性组数（每行末尾的列数）
    print(f"dumping train crops ...")
    crops, clss, attrs_list = dump_crops(model, head, splits, attr_dims, args.imgsz, "train", n_max)
    print(f"  crops: {crops.shape}")

    print(f"training head offline ({args.epochs} epochs) ...")
    net = train_head(head, crops, clss, attrs_list, attr_dims, args.epochs, args.lr,
                     str(next(model.parameters()).device))
    transplant(model, head, net)

    out = args.out or str(Path(args.weights).with_name(Path(args.weights).stem + "_attr.pt"))
    torch.save({"model": model}, out)
    print(f"final model saved -> {out}")

    print("val self-eval (部署协议):")
    quick_eval(out, splits, attr_dims, args.imgsz, n_max)

    if args.export_onnx:
        YOLO(out).export(format="onnx", imgsz=args.imgsz)
        print(f"onnx exported -> {Path(out).with_suffix('.onnx')}")


if __name__ == "__main__":
    main()
