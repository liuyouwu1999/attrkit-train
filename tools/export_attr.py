#!/usr/bin/env python3
"""导出带逐实例属性输出的 ONNX（end2end: output0 + attr_topk）。

需在执行过 install_attr.py 的环境里运行（exporter 需识别 DetectWithAttributes）。

用法：
    python tools/export_attr.py --weights best.pt --imgsz 416 [--out-dir exports]
"""
import argparse
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--weights", required=True)
    ap.add_argument("--imgsz", type=int, default=416)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.weights)
    path = model.export(format="onnx", imgsz=args.imgsz)
    print(f"exported: {path}")

    import onnxruntime as ort

    s = ort.InferenceSession(str(path))
    print("inputs:", [(i.name, i.shape) for i in s.get_inputs()])
    print("outputs:", [(o.name, o.shape) for o in s.get_outputs()])
    if args.out_dir:
        dest = Path(args.out_dir)
        dest.mkdir(parents=True, exist_ok=True)
        target = dest / Path(path).name
        shutil_copy(path, target)
        print(f"copied to: {target}")


def shutil_copy(src, dst):
    import shutil

    shutil.copy2(src, dst)


if __name__ == "__main__":
    main()
