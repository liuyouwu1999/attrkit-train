# 导出与模型输出布局

本文描述 attrkit 工具链的输出布局格式；推理端 attrkit-infer 按此解码。

## 导出命令

```bash
yolo export model=best.pt format=onnx imgsz=416   # 安装补丁后的环境
# 或 python tools/export_attr.py --weights best.pt --imgsz 416
```

## 输入

`images [1, 3, imgsz, imgsz]`，RGB、/255 归一化、letterbox（对称 pad 114，左/上 pad =
round(边差/2 − 0.1)）。

## 输出（end2end 导出，固定 topk=300）

| 张量 | 形状 | 语义 |
|---|---|---|
| `output0` | `[1, 300, 6]` | 检测行：`x1, y1, x2, y2, conf, cls`（输入尺度像素坐标，已按 conf 降序） |
| `attr_topk` | `[1, 300, Dc]` | 逐检测行属性 logits，与 `output0` 行一一对齐 |

- `Dc` = 该模型全部属性组的值数之和（按 data yaml `attributes` 的类目顺序、组内值序拼接）；
  demo（vehicle/type）`Dc = 3`。
- 解码：对每行按属性组切段 argmax（组内值顺序与 INI `attr<N>_values` 一致）；
- 无属性类别或 `Dc` 不匹配时，推理端如实不产出该框属性。
- **格式限制（v1）**：属性列按「全部属性组的值数之和 Dc」统一对齐，所有类别共享同一套
  属性声明（组数不限，person 的 helmet+phone 双组即属此列）。不同类别各挂不同属性组
  （类别 0 与类别 1 组合不同）需要按类别拆分列窗口的升级语义——推理端会对 Dc 不匹配的类
  如实留空属性，roadmap 跟踪。
- conf 为 one2one 分支校准值，与 `.pt predict`（one2many+NMS）数值不逐位相等——
  对拍脚本按功能等价处理（见 attrkit-infer `tools/parity_check.py` 的分级断言）。

## 分割属性模型（四路输出）

分割属性模型（`yolo26-attr-seg-n`，属性头 `attr_mode=roi`）在检测两路之外增加
掩码两路，共四个输出；`output0` 与 `attr_topk` 的形状、`Dc` 语义与解码规则与
上表完全一致。推荐入口 `tools/attr_train.py`（产出 `<best>_attr.pt`），导出命令相同。

| 张量 | 形状 | 语义 |
|---|---|---|
| `mask_coeff` | `[1, 300, 32]` | 逐检测行掩码系数（32 个原型系数），与 `output0` 行一一对齐 |
| `proto` | `[1, 32, Ph, Pw]` | 原型图；416 输入为 `[1, 32, 104, 104]`（imgsz/4），非方形输入按 imgsz/4 等比变化 |

掩码还原（推理端实现契约，Python 参考实现与 C++ 引擎两侧已通过 parity 对拍，
对拍工具 attrkit-infer `tools/parity_check.py`，参考实现 `seg_restore_mask`；
C++ 侧 `onnx_yolo26_seg_attr.cpp`）：

1. 在 `proto` 网格上、仅对检测框覆盖的网格单元计算
   `m = sigmoid(Σ_k coeff[k] · proto[k][gy][gx])`，原型寻址为行主序
   `proto[k * Ph * Pw + gy * Pw + gx]`，框外单元不参与；
2. 网格掩码双线性上采样到输入尺寸；
3. 按输入→原图的 letterbox 逆映射取回原图分辨率，阈值 0.5 二值化。

属性头形态：`attr_topk` 由图内 GridSample 对 300 个检测框裁块产出（框每边外扩
10%，与离线训头几何一致），`attr_roi_level=0` 单层（P3）或 `-1` 多层（P3/P4/P5
塔）；两种形态输出 schema 与检测版无差别，推理端无感知。推理端按「输出含
`proto`」自动路由到分割解码（attrkit-infer 门面），无需手工配置。

## reg_max 说明

attr 模板 `reg_max=1`（box 通道直出 l,t,r,b）；若改用 `reg_max>1` 的基座，导出/解码
需加 DFL softmax 加权求和，本格式暂不覆盖。
