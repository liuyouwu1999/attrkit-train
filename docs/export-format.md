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

## reg_max 说明

attr 模板 `reg_max=1`（box 通道直出 l,t,r,b）；若改用 `reg_max>1` 的基座，导出/解码
需加 DFL softmax 加权求和，本格式暂不覆盖。
