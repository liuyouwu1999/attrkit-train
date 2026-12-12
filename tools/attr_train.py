#!/usr/bin/env python3
"""属性模型全自动训练入口：主训练 → 属性头自动离线训练+移植 → 最终可导出模型。

用法（打过 attrkit 补丁的 ultralytics 环境）:
    python tools/attr_train.py task=segment model=cfg/models/26/yolo26-attr-seg-n.yaml \
        data=datasets/vehicle-attr-seg/data.yaml imgsz=416 epochs=200 batch=32 \
        s2_epochs=120 s2_roi_level=-1 s2_export_onnx=1

= 普通训练参数 + s2_ 前缀的第二阶段参数：
    s2_roi_level   属性头裁块层（-1 = 全部 FPN 层多层塔，默认）
    s2_epochs      属性头离线训练轮数（默认 120）
    s2_export_onnx 训完是否自动导出 ONNX（默认 1）

流程：主训练照常进行（产物 best.pt）→ 属性头按 GT 框裁块离线训练（类平衡 CE，
几分钟）→ 权重移植回模型 → 保存 <best>_attr.pt（可直接 yolo export / 部署）。
"""
import subprocess
import sys
from pathlib import Path


def smart(v: str):
    """CLI 字符串 → int/float/bool/None/str（与 ultralytics CLI 入口同规则）。"""
    low = v.lower()
    if low in ("true", "false"):
        return low == "true"
    if low in ("none", "null"):
        return None
    try:
        return int(v)
    except ValueError:
        pass
    try:
        return float(v)
    except ValueError:
        pass
    return v


def main():
    overrides, s2 = {}, {"roi_level": "-1", "epochs": "120", "export_onnx": "1"}
    for a in sys.argv[1:]:
        k, _, v = a.partition("=")
        if k.startswith("s2_"):
            s2[k[3:]] = smart(v)
        elif k:
            overrides[k] = smart(v)
    if "data" not in overrides:
        raise SystemExit("缺少 data= 参数")

    # task 不能 pop：DEFAULT_CFG 含该键，SegmentationTrainer 会往 overrides 写 task，缺失反而对齐失败
    task = overrides.get("task") or ("segment" if "seg" in str(overrides.get("model", "")) else "detect")
    if task == "segment":
        from ultralytics.models.yolo.segment import SegmentationTrainer as Trainer
    else:
        from ultralytics.models.yolo.detect import DetectionTrainer as Trainer

    from ultralytics.cfg import get_cfg

    # 必须用关键字传 overrides（位置参数会被当作基础配置，丢掉 DEFAULT 的全部默认键）
    cfg = get_cfg(overrides=overrides)

    print(f"[attr_train] task={task} 主训练开始 ...")
    trainer = Trainer(cfg=cfg)
    trainer.train()
    best = str(trainer.best)
    print(f"[attr_train] 主训练完成: {best}")

    out = Path(best).with_name(Path(best).stem + "_attr.pt")
    cmd = [
        sys.executable, str(Path(__file__).with_name("attr_stage2.py")),
        "--weights", best, "--data", overrides["data"],
        "--imgsz", str(overrides.get("imgsz", 416)),
        "--roi-level", s2["roi_level"], "--epochs", s2["epochs"],
        "--out", str(out),
    ]
    if int(s2.get("export_onnx", 1)):
        cmd.append("--export-onnx")
    print(f"[attr_train] 第二阶段（属性头离线训练+移植）...")
    subprocess.run(cmd, check=True)
    print(f"[attr_train] 完成。部署模型: {out}"
          + (f" / {Path(out).with_suffix('.onnx')}" if int(s2.get("export_onnx", 1)) else ""))


if __name__ == "__main__":
    main()
