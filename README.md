<div align="center">

<img src=".github/assets/logo.png" width="140" alt="attrkit logo"/>

# attrkit-train — attr-YOLO

**让 YOLO 的检测框逐实例输出属性**

[![License: AGPL v3](https://img.shields.io/badge/License-AGPL%20v3-blue.svg)](LICENSE)
![Based on](https://img.shields.io/badge/based%20on-Ultralytics%208.4.225-0B5CB5)

简体中文 | [English](README.en.md)

> 本项目在 Ultralytics AGPL-3.0 之上扩展，与 Ultralytics 无隶属或背书关系。

ultralytics==8.4.225 的扩展：让检测框逐实例带属性（如 `type: bus/car/truck`）。

[安装](#安装三步) · [训练详解](#训练详解) · [为什么要用属性](#为什么要用属性) · [支持矩阵](#支持矩阵) · [Demo](#demococo-2017-车辆子集可复现) · [生态](#生态)

</div>

## 生态

- [attrkit-label](https://github.com/liuyouwu1999/attrkit-label)：通用属性标注工具（GPL-3.0）
- [attrkit-infer](https://github.com/liuyouwu1999/attrkit-infer)：C++ 推理引擎（MIT），按本仓导出格式解码

## 为什么要用属性

要判断「这个人有没有戴头盔」「这辆车是不是货车」，常见做法有两种：训一个检测模型，再串几个分类模型判状态；或者把状态直接编进类别，比如把 person_no_helmet 当作一个类别。在 attrkit 里，状态不占用类别：「人」是一个类别，戴没戴头盔、穿没穿反光衣、有没有拿危险物品，这些状态作为属性随检测框一起输出。好处有五条：

1. 状态编进类别时，类别数会随属性组合增加，标注规范也要跟着扩展；做成属性，新增状态时补一份属性标注，类别表不变。
2. 打电话和不打电话的人，画面上差别不大。拆成两个类别，模型容易在同一个人身上输出两个位置几乎重合、类别不同的框，两个结果还可能同时保留。做成属性后，同一个属性下的各选项互斥，解码时每个属性只取一个值，一个框上不会同时出现「打电话」和「没打电话」，框的数量也只由检测头决定。
3. 部署时只用一个模型，一次前向同时输出框和属性，不用串分类网络。内存占用和推理延迟都更低，适合边缘设备。
4. 新增属性时，补标注、微调属性头，检测主干不用重新训练。
5. 验证阶段输出逐属性 AP。级联方案里，状态由分类网络判定，指标是分类指标，与检测指标分开计算，某个状态出了问题要在多个模型之间排查；状态编进类别时，单个类别的 AP 混合了框准不准和状态判没判对两种误差，状态本身的效果拆不出来。属性方案按属性组算 AP，哪个属性值效果差，就针对哪个属性补数据。

```
data.yaml(attributes 声明) ──▶ python install_attr.py ──▶ YOLO 训练（检测+属性头）
                                                       ──▶ val（含逐属性指标）
                                                       ──▶ 导出 ONNX + 属性 INI
```

## 安装（三步）

```bash
pip install ultralytics==8.4.225
python install_attr.py                # 版本门禁 + 锚点补丁 + overlay + 冒烟自检
yolo detect train data=<你的data.yaml> model=cfg/models/26/yolo26-attr-n.yaml imgsz=416
```

- `install_attr.py` 只支持 **ultralytics==8.4.225**（受测版本）；已安装环境请先 `--uninstall`
- 任一步失败自动回滚（恢复官方原件 + 删除拷入文件），不留半打状态
- 卸载：`python install_attr.py --uninstall`
- AGPL 说明：本仓含 Ultralytics 官方文件的修改版（AGPL-3.0 §5(a) 已标注）；把模型部署为
  网络服务时按 AGPL §13 需向服务用户提供源码

### 快速开始（内置示例数据）

还没有属性数据的话，先跑通基本训练（无 GPU 也可）：

```bash
python tools/make_example_dataset.py --out datasets/example-vehicle
yolo detect train data=datasets/example-vehicle/data.yaml \
    model=cfg/models/26/yolo26-attr-n.yaml imgsz=416 epochs=20 batch=8
```

脚本生成合成车辆图 + `type: bus/car/truck` 属性标签，`data.yaml` 已写好属性声明，
训练日志末尾会出现逐属性指标（Attribute Detection Metrics）。

## 训练详解

### 网络结构与数据流

![architecture](docs/architecture.png)

*训练与部署全景：(a) 双分支检测与属性预测；(b) 属性感知的联合优化（独立 TAL 分配 + 逐值 focal，权重不衰减）；(c) 部署流程——ONNX 固化导出、C++ 引擎 INI 驱动解码、JSON 输出。*

两个输出张量（导出详情见 [docs/export-format.md](docs/export-format.md)）：

| 张量 | 形状 | 含义 |
|---|---|---|
| `output0` | `[1,300,6]` | end2end 检测行：x1, y1, x2, y2, conf, cls |
| `attr_topk` | `[1,300,Dc]` | 逐检测行属性 logits，Dc = 该类目属性值总数，按 data yaml 声明顺序拼接 |

检测头内部结构：

![head](docs/head_architecture_zh.svg)

*DetectWithAttributes 检测头（P3/P4/P5 为 PAN 融合后的输出，头内不再做通道融合）：两个分支结构相同、权重独立，官方 cv2（框）/ cv3（类别）不动，新增属性分支 cv4——每个尺度 3 层 Conv 3×3 后接 1×1 输出 Dc 通道，逐锚点给出属性 logits（c4 = max(C3/2, 2·Dc, 32)）。one2one 分支的 cv4 是独立副本、梯度不截断；end2end 解码按类别分数取 Top-300，用同一份索引从 cv4 属性图取行，得到与 output0 行行对齐的 `attr_topk`。`attr_mode=roi` 时 cv4 换成 RoIAlign 7×7 + 两层卷积 + FC，对每个框按同等分辨率判属性（可选）。*

### 属性损失

- 在 TAL 分配的正样本锚点上，对每个属性值做 focal 分类（`attr_gamma=2.0`、`attr_alpha=0.25`）
- 总损失 = 检测损失（box + cls + dfl）+ `attr` 权重（默认 `0.5`）× 属性损失
- 属性梯度回传 backbone（`attr_one2one_detach=False` 默认）：属性任务参与特征学习，
  检测 mAP50 无可见下降（消融 0.649 vs 0.648）
- 属性分支使用独立分配器（`attr_assign=[10,3]` 默认：每个 GT 的 3 个最优锚点参与属性监督，
  不复用检测的 one2one 分配）且权重全程不衰减（`attr_no_decay=True` 默认，不再乘 one2many
  的 0.8→0.1 调度）——消融显示去掉这些修正、回到最初配置，type 准确率会从 90.0% 掉回 87.8%
- 属性头另支持 RoI 模式（`attr_mode=roi`）：每个框在 P3 上池化 7×7 特征后判别，
  监督密度与裁剪分类器对齐；默认 dense 逐锚点模式在本 demo 上更优
- 类别不均衡另有 `attr_cb_beta`、`attr_logit_adj_tau` 两个可调参数

### 分割属性头与两阶段属性训练

`spike/attr-seg` 分支新增实例分割属性头 `SegmentWithAttributes`：在 yolo26-seg 的掩码头上并行一组属性分支（`attr_mode=roi` 单层，或 `attr_roi_level=-1` 启用 P3/P4/P5 多层塔），导出为四路输出（output0 / attr_topk / mask_coeff / proto）：前两者的格式与检测版一致，mask_coeff 与 proto 为 yolo26-seg 原生格式。

分割任务上属性头推荐两阶段训练，`tools/attr_train.py` 一条命令完成全程（imgsz 贯穿两阶段，以 `imgsz=416` 形式传入，默认 416）：

```bash
python tools/attr_train.py task=segment model=cfg/models/26/yolo26-attr-seg-n.yaml \
    data=<你的data.yaml> imgsz=416 epochs=200 batch=32
```

1. **主训练**：掩码、检测与 dense 属性头照常联合训练；
2. **属性头离线重训**（自动执行）：冻结主体，按 GT 框（每边外扩 10%）在特征图上裁块，把属性头当独立分类器重训（类平衡交叉熵），再把权重装回模型，产出 `<best>_attr.pt`（可直接 `yolo export`）。

分两步的原因：掩码、语义分割与属性任务共享同一组特征，联合训练后期属性头学到的稀有取值判断会被其他任务的梯度冲掉；冻结主体单独训头能保留这个解。两阶段只重训属性头，主体与检测/掩码头权重不变，检测与掩码指标与联合训练一致。

vehicle 数据集（COCO 车辆子集，沿用 COCO 类别作 type 标注、附分割多边形；15000 训练 / 707 验证，未随仓库发布）上的同口径对比（属性 top-1 准确率：预测框与 GT 框 IoU≥0.5 同类匹配后逐实例判型，两方案共享同一检测主体、匹配集一致，1312 实例）：

| 方案 | 总体 | bus | car | truck |
|---|---|---|---|---|
| dense 联合 | 77.4% | 39.8% | **99.0%** | 28.0% |
| 两阶段 | **84.5%** | **78.5%** | 92.9% | **58.2%** |

car 上 99.0%→92.9% 是类平衡加权的有意取舍：权重向稀有取值（bus/truck）倾斜，
增益以常见类的小幅回撤为代价。

数字与评估协议详见 [assets/attrseg/comparison_metrics.md](assets/attrseg/comparison_metrics.md)。检测头没有掩码/语义任务竞争，dense 联合仍是最优（89.3% 对两阶段 87.7%，另一套检测标注数据），检测默认保持 dense 不变。

只补训已有模型的属性头：

```bash
python tools/attr_stage2.py --weights runs/xxx/weights/best.pt \
    --data <你的data.yaml> --roi-level -1 --export-onnx
```

### 指标

`yolo detect val` 在检测指标之外输出逐属性 AP / Recall，哪档状态弱看分档指标就知道。
验证 fitness 同步扩展为 `0.50·mAP50-95 + 0.15·P + 0.10·R + 0.25·attr_mAP`，best.pt 按
该综合分选择（见 `docs/modifications.md`）。

## 支持矩阵

| ultralytics | 状态 |
|---|---|
| 8.4.225 | ✅ tested |
| 其他 8.4.x | ⚠️ 锚点按版本制作，未受测不保证 |

已知限制：`yolo predict` 的结果对象暂不携带属性字段，属性消费走导出 ONNX + INI 路径
（见 [attrkit-infer](https://github.com/liuyouwu1999/attrkit-infer)）。

## Demo（COCO 2017 车辆子集，可复现）

car/bus/truck 三类合并为 `vehicle`，原类别名转成逐实例属性 `type: bus/car/truck`——
属性标签直接来自 COCO 原类别标注，零人工属性标注，crowd 框剔除（CC BY 4.0）。

COCO demo 只有单属性，是本方案优势最小的场景，数字读作保守下界：属性数增多时，属性方案成本
几乎不变（类别表不动，属性头只需加宽 1×1 输出层到 Dc），两段式按属性数线性加分类头和前向，
拆类别按组合爆炸（单类 3 属性 × 3 值 = 27 个子类）。设计上的优势空间在多类别、多属性的自建数据上。

- 数据：train2017 车辆图子集 15,000 图 / 57,471 框（含稀有类全保留，纯 car 图抽样），
  val2017 车辆图 707 图 / 2,615 框做验证
- 训练：`yolo26-attr-n @ 416, 200 epochs, batch 32`（单卡，156 分钟）；对比用的合并单类
  检测器、拆类别检测器、分类器同数据、同轮数

各指标的计算方式与含义：

| 指标 | 计算与含义 |
|---|---|
| 检测 mAP50 / mAP50-95 | COCO 标准检测 AP，只评框、不评属性；50 = IoU 阈值固定 0.5，50-95 = 阈值从 0.5 到 0.95 取平均 |
| Precision / Recall | `yolo val` 输出的框级查准率 / 查全率 |
| type 属性准确率 | 与 GT 匹配上的框中，属性预测正确的比例——先看框对不对，再看框上的类型对不对 |
| 逐值 F1 | bus / car / truck 每个取值各自算 precision 与 recall 的调和平均 |
| 联合召回 / 联合精度 | 分子是「框对且类型对」的预测框数，分母分别为全部 GT（2,615）/ 全部预测框——定位与属性一起考核 |
| 同主体重复框 | 没匹配上 GT、但与某个 GT IoU≥0.5 的预测框：同一个主体被报了两次以上 |
| 参数量 / ONNX 权重 / GPU·CPU 延迟 | 模型规模与推理开销；延迟的测量口径见表后说明 |

| 指标 | 数值 |
|---|---|
| 检测 mAP50 / mAP50-95（`yolo val`，0–1） | 0.649 / 0.422 |
| Precision / Recall（0–1） | 0.802 / 0.540 |
| type 属性准确率（%，匹配对，导出 ONNX） | 90.0 |
| 逐值 F1 bus / car / truck（0–1） | 0.715 / 0.610 / 0.436 |

### 同协议三方案对比

conf 0.25，IoU≥0.5 匹配，同一 707 图 val；召回/精度/重复框取 one2one 无 NMS 路径（导出
ONNX 的部署口径）。联合口径：框对且类型对才算检出正确。两段式 = 合并单类检测器出框后逐框
裁剪送分类器，类型贴回框上一起算。每列最优加粗。

| 方案 | 检测 mAP50（0–1） | 联合召回 (%) | 联合精度 (%) | type 准确率 (%) | 同主体重复框（个） | 参数量 (M) | ONNX 权重 (MB) | GPU 延迟 (ms) | CPU 延迟 (ms) |
|---|---|---|---|---|---|---|---|---|---|
| 拆类别（三类检测器） | 0.590 | 44.1 | 74.0 | **90.4** | 135 | **2.5M** | **9.7MB** | **9.0ms** | 13.3ms |
| 检测+分类两段式 | **0.649** | **45.8** | 72.6 | 89.5 | 117 | 4.04M | 15.9MB | 12.3ms | 24.1ms |
| 属性模型 | **0.649** | 44.4 | **76.5** | 90.0 | **80** | 2.87M | 10.5MB | 9.6ms | **12.6ms** |

实验指标口径如下：mAP50 为各模型最终 epoch 在验证集上的评估；GPU 延迟基于 NVIDIA GPU 上的
PyTorch .pt 模型测得，CPU 延迟基于 ONNX Runtime 部署解码流程测得，均按 batch size 为 1、warmup 5 次后取 40 图 × 3 轮的单图平均延迟（ms/图）。

结果可解读如下：拆类别方案损伤了检测本身，mAP50 低约 6 个百分点，重复框最多；两段式方案
召回最高，其原因在于专用分类器接收的裁剪输入更干净，但该方案需两次前向、模型权重/参数量
最大、延迟最高；属性模型方案未造成检测性能下降，预测精度（框与类型联合口径）最高，重复框
约为拆类别方案的六成，且 CPU 延迟最低、单模型单前向，类型准确率与拆类别方案相当
（90.0% 对 90.4%）。

联合召回可分解为纯框召回与类型正确率之积（49.3% × 90.0% ≈ 44.4%）。属性模型方案的纯框
召回排名第二（49.3%，高于拆类别的 48.7%）。在三个方案均匹配的同一批 1,127 个 GT 上，类型
正确率为属性模型 91.7%、拆类别 91.0%、两段式 90.7%——属性模型居首，表明监督配置修正后
（监督配置消融见属性损失节），共享 backbone 上的属性分支在类型判别上已不弱于专职分类方案（详见
`assets/demo/comparison_metrics.md`）。

需注意，类型准确率的分母为各方案自身匹配到的框；召回越积极，分母中包含的难样本越多，该
指标越容易被压低，因此跨方案直接比较会放大差异。统一比较应以同批口径（上述 1,127 个 GT）
及分母恒为全部 GT 的联合召回为基准；类型准确率仅用于单方案内部诊断。

### 重复框与置信度

`yolo predict` 默认走 one2many + NMS（NMS IoU 0.45），导出 ONNX 走 one2one、无 NMS。
三个模型各单次训练 200 epochs；预测按置信度降序贪心匹配 GT（IoU>0.5），框对且类型对才
算检出正确（联合口径）；未匹配且与任一 GT IoU≥0.5 的框计为重复框。数据由
`tools/eval_duplicates.py` 产出，脚本内置自检：属性 NMS 路径与 `predict` 逐框对齐
（50 图）、属性 .pt 与 ONNX 前向对拍（20 图）、离线过滤阈值与直推对拍（每路径 40 图）。

#### one2many + NMS（`yolo predict` 默认路径）

召回 / 精度（%，联合口径；每列召回与精度各自最优加粗）：

| 方案 | 召回/精度 0.25 | 召回/精度 0.30 | 召回/精度 0.35 | 召回/精度 0.40 | 召回/精度 0.45 | 召回/精度 0.50 |
|---|---|---|---|---|---|---|
| 拆类别 | 44.2 / 79.5 | 41.4 / 81.7 | 38.5 / 84.0 | 36.4 / **86.6** | 33.6 / **89.1** | 30.6 / **89.8** |
| 检测+分类两段式 | **45.7** / 78.5 | **43.6** / 82.2 | **41.2** / 83.6 | **38.0** / 84.9 | **35.5** / 86.0 | **33.0** / 86.6 |
| 属性模型 | 42.8 / **81.8** | 40.5 / **83.9** | 38.2 / **86.0** | 35.8 / 86.4 | 33.4 / 87.0 | 30.5 / 87.5 |

同主体重复框数（个；全 val 计数，每列最优加粗；括号内为跨类个数——预测类型与所覆 GT 不同）：

| 方案 | 0.25 | 0.30 | 0.35 | 0.40 | 0.45 | 0.50 |
|---|---|---|---|---|---|---|
| 拆类别 | 44 (28) | 38 (25) | 29 (19) | 20 (12) | 10 (6) | 6 (4) |
| 检测+分类两段式 | 4 | 1 | **0** | **0** | **0** | **0** |
| 属性模型 | **1** (1) | **0** | **0** | **0** | **0** | **0** |

#### one2one 无 NMS（导出 ONNX 的部署路径）

| 方案 | 召回/精度 0.25 | 召回/精度 0.30 | 召回/精度 0.35 | 召回/精度 0.40 | 召回/精度 0.45 | 召回/精度 0.50 |
|---|---|---|---|---|---|---|
| 拆类别 | 44.1 / 74.0 | 41.4 / 78.7 | 39.1 / 81.4 | 36.6 / **84.4** | 34.1 / **87.4** | 31.5 / **89.4** |
| 检测+分类两段式 | **45.8** / 72.6 | **43.3** / 77.0 | **40.5** / 79.6 | **38.7** / 82.1 | **36.5** / 83.4 | **34.0** / 84.0 |
| 属性模型 | 44.4 / **76.5** | 42.4 / **80.1** | **40.5** / **82.3** | 38.3 / 84.2 | 36.3 / 85.4 | 33.6 / 86.3 |

同主体重复框数（个；全 val 计数，每列最优加粗；括号内为跨类个数——预测类型与所覆 GT 不同）：

| 方案 | 0.25 | 0.30 | 0.35 | 0.40 | 0.45 | 0.50 |
|---|---|---|---|---|---|---|
| 拆类别 | 135 (33) | 85 (20) | 58 (10) | 36 (6) | 17 (2) | 8 |
| 检测+分类两段式 | 117 (6) | 70 (2) | 48 | 31 | 23 | 15 |
| 属性模型 | **80** (5) | **44** (3) | **32** (1) | **22** (1) | **13** | **5** |

读法：one2many + NMS 下拆类别剩下的重复框基本都是跨类的（同一主体同时报 bus 和 truck），
类内 NMS 抑制不掉，提置信度也滤不干净；单类方案 conf≥0.35 后为 0。one2one 下属性模型的
重复框在全部置信度上最少，0.50 三者收敛到个位数且属性模型最少（5 对 8 / 15）。召回/精度
的模式两条路径一致：两段式召回最高，属性模型在 conf≤0.35 上精度最高，高置信度端拆类别
反超（留下的框少而准）；属性模型召回比两段式低约 1.4 个点，换的是单模型单前向、最少的
重复框与最快的 CPU 解码。

推理效果（[attrkit-infer](https://github.com/liuyouwu1999/attrkit-infer) 对导出 ONNX 的真实输出）：

![predicted](assets/demo/predicted.jpg)

### 评测复现（数据与权重）

本文所有表格可随时重测：val 集与全部权重都放在
[Release v0.1.0](https://github.com/liuyouwu1999/attrkit-train/releases/tag/v0.1.0) 资产里。

| 资产 | 内容 |
|---|---|
| `vehicle_attr_val.zip` | 707 图 val 集（`images/val` + `labels/val` + `data.yaml`；COCO val2017 车辆子集，CC BY 4.0） |
| `best-attr.pt` / `best-attr.onnx` / `attr.ini` / `labels.txt` | 属性模型权重 / 导出 ONNX / 属性 INI / 类目表 |
| `best-det-merged.pt` / `best-det-split3.pt` / `best-cls-crop.pt` | 对比用的合并单类检测器 / 拆类别检测器 / 裁剪分类器 |
| `sample.jpg` / `py_ref.json` | 对拍样图与 Python 参考输出（配 attrkit-infer 的 `tools/parity_check.py`） |

下载后在打过补丁的 ultralytics==8.4.225 环境里跑（`eval_duplicates.py` 产出上文两张
置信度表，`eval_latency.py` 产出延迟与权重大小）：

```bash
unzip vehicle_attr_val.zip -d datasets/
python tools/eval_duplicates.py --data-root datasets/vehicle_attr_val \
    --det best-det-merged.pt --cls best-cls-crop.pt \
    --split best-det-split3.pt --attr best-attr.pt --attr-onnx best-attr.onnx \
    --out duplicates.json
python tools/eval_latency.py --data-root datasets/vehicle_attr_val \
    --det best-det-merged.pt --cls best-cls-crop.pt \
    --split best-det-split3.pt --attr best-attr.pt --attr-onnx best-attr.onnx \
    --onnx-dir onnx_cache --out latency.json
```

训练集（train2017 车辆图子集 15,000 图）体积大、可从 COCO 官方直接下载，用
`tools/convert_coco.py` 转成本仓属性标签格式后按上文参数复现训练。完整对比数据见
`assets/demo/comparison_metrics.md` 与 `assets/demo/duplicates.json`。复现命令与转换脚本
都在 `tools/`，demo 资产（ONNX/INI/样图/对拍参考）在 `assets/demo/`。

## 属性声明（data yaml）

```yaml
nc: 1
names: {0: vehicle}
attributes:
  0:
    type: [bus, car, truck]
```

一个类别挂多组属性时按声明顺序拼接，例如 person 同时挂 helmet 与 phone
（完整模板见 `examples/person-attr.yaml`）：

```yaml
nc: 1
names: {0: person}
attributes:
  0:
    helmet: ['no', 'yes']
    phone: ['not_calling', 'calling']
```

单属性组模板见 `examples/vehicle-attr.yaml`。

## 模型输出布局

导出的 ONNX 含 `output0 [1,300,6]`（end2end 检测行：x1,y1,x2,y2,conf,cls）与
`attr_topk [1,300,Dc]`（Dc = 属性值总数，demo 为 3；逐检测行、按 data yaml 属性值序
拼接的 logits）——完整说明见 [docs/export-format.md](docs/export-format.md)，推理端
[attrkit-infer](https://github.com/liuyouwu1999/attrkit-infer) 按 INI + 该格式解码。

## 工具

- `tools/make_example_dataset.py` — 生成合成示例数据集（快速开始）
- `tools/convert_coco.py` — COCO 2017 → 属性标签格式（Demo 复现用）
- `tools/eval_duplicates.py` — 三方案 × 两条推理路径的重复框与联合召回/精度（置信度扫描，Demo 表格）
- `tools/eval_latency.py` — 三方案的参数量、ONNX 权重大小与 GPU/CPU 延迟
- `tools/export_attr.py` — 导出带属性输出的 ONNX
- `tools/gen_attr_ini.py` — 从 data yaml 生成属性 INI
- `tools/strip_metadata.py` — 剥离导出 ONNX 的非推理元数据（时间/框架版本）
- `tools/attr_stage2.py` — 对已训好的模型离线重训属性头并移植（两阶段属性训练第二阶段）
- `tools/attr_train.py` — 主训练 + 属性头自动离线训练 + 导出，一条命令（分割属性推荐入口）

## License

AGPL-3.0 — 见 [LICENSE](LICENSE)。重分发的 Ultralytics 官方文件修改版逐文件清单见 [docs/modifications.md](docs/modifications.md)（§5(a)）。
