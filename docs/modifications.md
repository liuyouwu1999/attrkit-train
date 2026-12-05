# Ultralytics 官方文件修改清单（AGPL-3.0 §5(a)）

本仓重分发 10 个 Ultralytics 8.4.225 官方文件的修改版。逐文件修改声明：

| 文件 | 方式 | 改动摘要 |
|---|---|---|
| `models/yolo/detect/val.py` | 整文件覆盖（overlays/val.py） | 逐实例属性指标（attr_mAP/precision/recall 与逐值 AP）；自定义 fitness（0.50·mAP50-95+0.15·P+0.10·R+0.25·attr_mAP，best.pt 按此选择）；COCO stats 链路适配；plots 块扩展键过滤 |
| `nn/tasks.py` | 锚点补丁 | import DetectWithAttributes；parse_model 分支；init_criterion 挂接 |
| `nn/modules/__init__.py` | 锚点补丁 | 导出 DetectWithAttributes |
| `models/yolo/detect/train.py` | 锚点补丁 | 属性损失接线与 has_attrs 装配 |
| `engine/exporter.py` | 锚点补丁 | DetectWithAttributes 强制 nms=False；ONNX 导出 attr_topk 输出 |
| `data/dataset.py` | 锚点补丁 | 标签属性列解析（逐实例属性） |
| `data/augment.py` | 锚点补丁 | 属性列随增强传播 |
| `data/utils.py` | 锚点补丁 | 属性标签验证与 -1 缺省填充 |
| `cfg/__init__.py` | 锚点补丁 | attr 损失增益超参 |
| `cfg/default.yaml` | 锚点补丁 | attr: 0.5 等属性超参缺省 |

新增（非官方文件）：`nn/modules/head_attr.py`、`utils/loss_attr.py`、
`cfg/models/26/yolo26-attr{,-n}.yaml`（文件头带 AGPL-3.0 声明）。
锚点原文与替换块见 `overlays/anchors.json`；逐项对应上游 diff 可由
`pure 8.4.225` 与安装后文件比对复现。
