#!/usr/bin/env python3
"""剥离 ONNX 元数据（导出时间/框架版本等非推理字段），输出 metadata-clean 模型。"""
import sys

import onnx

src = sys.argv[1]
m = onnx.load(src)
del m.metadata_props[:]
onnx.save(m, src)
print(f"metadata stripped: {src} ({len(m.metadata_props)} props remain)")
