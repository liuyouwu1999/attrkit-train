# Ultralytics YOLO, AGPL-3.0 License - https://ultralytics.com/license
"""Segmentation head with per-instance attribute prediction for YOLO26.

[attrkit-train modification 2026-12-08] New module (seg spike).

SegmentWithAttributes 在 Segment26（原生 yolo26-seg 头）上加属性分支，与
DetectWithAttributes 之于 Detect 同构：
- 分割侧沿用 Segment26 原语义：Proto26 多尺度 proto + cv4 mask 系数分支（含
  one2one），mask loss 由 v8SegmentationAttributeLoss(SegmentLoss26) 负责；
- 属性侧复用 DetectWithAttributes 的 dense 结构，但分支挂载名改为
  attr_cv4 / one2one_attr_cv4 —— Segment26 的 cv4 / one2one_cv4 已被 mask
  系数分支占用，同名会互相覆盖；属性分支命名与检测版 checkpoint 不兼容，
  属预期（seg 模型本就是新训练）；
- attr_mode=roi 时与 DetectWithAttributes 同构：dense 分支换成 RoI 池化头
  （RoIAttributeHead 单层 / MultiRoIAttributeHead 多层，GT 框 / topk 框每边
  外扩 10% 后裁块过小分类器），训练期逐 GT 一份交叉熵，导出期对 300 个框
  池化出 attr_topk，输出 schema 不变。

导出语义（end2end，与 DetectWithAttributes 对齐）：
    (y, attr_topk, mask_coeff_topk, proto)
    y               [1, 300, 6]     x1 y1 x2 y2 conf cls（输入尺度像素坐标）
    attr_topk       [1, 300, Dc]    逐检测行属性 logits（组序/值序同检测版）
    mask_coeff_topk [1, 300, nm]    逐检测行 mask 系数（与 y 行一一对齐）
    proto           [1, nm, h, w]   原生 proto（mask = sigmoid(Σ coeff × proto)）
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn

from ultralytics.utils import LOGGER

from .conv import Conv
from .head import Segment26
from .head_attr import MultiRoIAttributeHead, ROI_PAD, RoIAttributeHead


class SegmentWithAttributes(Segment26):
    """YOLO26 Segment head with per-instance attribute prediction (dense mode)."""

    def __init__(
        self,
        nc: int = 80,
        nm: int = 32,
        npr: int = 256,
        reg_max: int = 16,
        end2end: bool = False,
        ch: list[int] | tuple[int, ...] = (),
        attributes: dict | None = None,
        attr_dims: dict | None = None,
    ):
        """Initialize segmentation head with attribute prediction.

        Args:
            nc (int): Number of classes.
            nm (int): Number of masks (proto channels).
            npr (int): Number of protos.
            reg_max (int): DFL bins (YOLO26 uses reg_max=1).
            end2end (bool): Whether to use end-to-end detection.
            ch (tuple): Channel sizes from backbone feature maps.
            attributes (dict): Attribute config {class_id: {attr_name: [val1, ...]}}.
            attr_dims (dict): Precomputed dims {class_id: [dim1, dim2, ...]}.
        """
        super().__init__(nc, nm, npr, reg_max, end2end, ch)

        self.ch = ch
        self.attributes = attributes or {}
        self.attr_dims = self._compute_attr_dims(self.attributes) if attr_dims is None else attr_dims
        self.has_attrs = len(self.attr_dims) > 0
        # 属性分支输入是否 detach（检测 one2one 分支持续 detach 不变；仅属性分支可配）
        self.attr_one2one_detach = True
        self.attr_dim_sums = {cls_id: sum(dims) for cls_id, dims in self.attr_dims.items()}
        self.max_attr_dim = max(self.attr_dim_sums.values()) if self.attr_dim_sums else 0
        # 属性头形态: "dense" = 逐锚点 cv4（旧 checkpoint 兼容）; "roi" = RoI 特征头（与检测版同构）
        self.attr_mode = "dense"

        if not self.has_attrs:
            return

        self._init_attr_branches(ch)
        if getattr(self, "one2one_cv2", None) is not None:  # 构造期结构检查（yaml end2end=True 才建）
            self.one2one_attr_cv4 = copy.deepcopy(self.attr_cv4)

    @staticmethod
    def _compute_attr_dims(attributes: dict) -> dict:
        """Compute attr_dims from attributes configuration."""
        attr_dims = {}
        for cls_id, attr_dict in attributes.items():
            if not attr_dict or not isinstance(attr_dict, dict):
                continue
            cls_id_int = int(cls_id) if isinstance(cls_id, str) else cls_id
            attr_dims[cls_id_int] = [len(values) for values in attr_dict.values()]
        return attr_dims

    def _init_attr_branches(self, ch: tuple) -> None:
        """Initialize per-class dense attribute branches (attr_cv4 / one2one_attr_cv4)."""
        self.attr_dim_sums = {cls_id: sum(dims) for cls_id, dims in self.attr_dims.items()}
        self.max_attr_dim = max(self.attr_dim_sums.values()) if self.attr_dim_sums else 0
        self.attr_cv4 = nn.ModuleDict()
        for cls_id, dims in self.attr_dims.items():
            total_attrs = sum(dims)
            c4 = max(ch[0] // 2, total_attrs * 2, 32)
            self.attr_cv4[str(cls_id)] = nn.ModuleList(
                nn.Sequential(
                    Conv(x, c4, 3),
                    Conv(c4, c4, 3),
                    Conv(c4, c4, 3),
                    nn.Conv2d(c4, total_attrs, 1),
                )
                for x in ch
            )
        # Match dtype/device with detection head (important for AMP)
        try:
            ref = self.cv2[0][0].conv.weight
            self.attr_cv4.to(device=ref.device, dtype=ref.dtype)
        except Exception:
            pass

    def _switch_to_roi(self) -> None:
        """与 DetectWithAttributes._switch_to_roi 同构：dense 分支换成 RoI 池化头。

        attr_roi_level<0 时启用多层头（每个 FPN 层一座塔）。
        """
        self.attr_mode = "roi"
        self.attr_cv4 = None
        if hasattr(self, "one2one_attr_cv4"):
            self.one2one_attr_cv4 = None
        self.attr_dim_sums = {cls_id: sum(dims) for cls_id, dims in self.attr_dims.items()}
        self.max_attr_dim = max(self.attr_dim_sums.values()) if self.attr_dim_sums else 0
        self.roi_level = int(getattr(self, "attr_roi_level", 0))
        self.roi_size = int(getattr(self, "attr_roi_size", 7))
        self.roi_pad = ROI_PAD
        if self.roi_level < 0:
            self.roi_head = MultiRoIAttributeHead(list(self.ch), self.max_attr_dim, self.roi_size)
        else:
            self.roi_head = RoIAttributeHead(int(self.ch[self.roi_level]), self.max_attr_dim, self.roi_size)
        self.attr_bias_init()
        # Match dtype/device with the detection head (important for AMP), same as _init_attr_branches
        try:
            ref = self.cv2[0][0].conv.weight
            self.roi_head.to(device=ref.device, dtype=ref.dtype)
        except Exception:
            pass

    def roi_pool(self, feat, boxes: torch.Tensor) -> torch.Tensor:
        """RoI 模式 helper：boxes (B, R, 4) 输入像素 xyxy 池化；feat 为 list 时逐层池化后拼通道。

        裁块前每边外扩 ROI_PAD（GT 框是贴多边形外接矩形的紧框，外扩保留车顶/车轮
        等判型上下文）；训练（GT 框）与导出（检测框）共用同一路径，保证读法一致。
        """
        from .head_attr import roi_align_export

        pad_x = (boxes[..., 2] - boxes[..., 0]).clamp(min=1.0) * ROI_PAD
        pad_y = (boxes[..., 3] - boxes[..., 1]).clamp(min=1.0) * ROI_PAD
        boxes = torch.stack(
            [
                (boxes[..., 0] - pad_x).clamp(min=0),
                (boxes[..., 1] - pad_y).clamp(min=0),
                boxes[..., 2] + pad_x,
                boxes[..., 3] + pad_y,
            ],
            -1,
        )
        if isinstance(feat, (list, tuple)):
            pooled = [
                roi_align_export(f, boxes, self.roi_size, 1.0 / float(self.stride[i]))
                for i, f in enumerate(feat)
            ]
            return torch.cat(pooled, 2)  # (B, R, sum(C), S, S) 沿通道拼接
        stride = float(self.stride[self.roi_level])
        return roi_align_export(feat, boxes, self.roi_size, 1.0 / stride)

    def roi_logits(self, pooled: torch.Tensor) -> torch.Tensor:
        """RoI 模式 helper：pooled (B, R, C, S, S) -> 属性 logits (B, R, max_attr_dim)。"""
        return self.roi_head(pooled)

    def apply_attribute_config(self, attributes: dict) -> bool:
        """按 data yaml 属性配置初始化或保留属性分支（dense attr_cv4 / RoI roi_head）.

        Returns:
            True = 本次重建了分支（fresh 训练，已做 attr bias 零初始化）；
            False = 配置未变，保留现有权重（resume/微调不丢已训练的属性分支）。
        """
        new_dims = self._compute_attr_dims(attributes or {})
        want_roi = getattr(self, "attr_mode_req", "dense") == "roi"
        if self.has_attrs and self.attr_dims == new_dims:
            if want_roi and getattr(self, "attr_mode", "dense") != "roi":
                # dims unchanged but the head shape is being switched (dense -> RoI)
                self._switch_to_roi()
                return True
            if not want_roi and getattr(self, "attr_mode", "dense") == "roi":
                # RoI checkpoint resumed with attr_mode=dense: rebuild the dense branches
                self.attr_mode = "dense"
                self.roi_head = None
                self._init_attr_branches(self.ch)
                if getattr(self, "one2one_cv2", None) is not None:
                    self.one2one_attr_cv4 = copy.deepcopy(self.attr_cv4)
                self.attr_bias_init()
                return True
            new_attrs = attributes or {}
            if self.attributes != new_attrs:
                LOGGER.warning(
                    "属性维度未变但值定义已变, 保留旧权重继续训练; "
                    "导出的 INI/schema 将使用新值定义, 请确认标签语义与权重兼容"
                )
            self.attributes = new_attrs
            return False
        self.attributes = attributes or {}
        self.attr_dims = new_dims
        self.has_attrs = bool(new_dims)
        if self.has_attrs:
            if want_roi:
                self._switch_to_roi()
                return True
            self._init_attr_branches(self.ch)
            if getattr(self, "one2one_cv2", None) is not None:
                self.one2one_attr_cv4 = copy.deepcopy(self.attr_cv4)
            self.attr_bias_init()
        return True

    def _forward_attr(self, x: list[torch.Tensor], branches: nn.ModuleDict) -> dict[str, torch.Tensor]:
        """Run attribute branches and return dict {cls_id: [N, sum(dims), L]}."""
        attr_preds = {}
        for cls_id, attr_branch in branches.items():
            attr_feats = []
            for i in range(self.nl):
                feat = attr_branch[i](x[i])
                bs, c, h, w = feat.shape
                attr_feats.append(feat.view(bs, c, h * w))
            attr_preds[cls_id] = torch.cat(attr_feats, 2)
        return attr_preds

    def _gather_attr_topk(
        self, attr_preds: dict[str, torch.Tensor], topk_idx: torch.Tensor, topk_labels: torch.Tensor
    ) -> torch.Tensor | None:
        """Gather attribute logits for top-k detections into a padded tensor."""
        if not attr_preds or self.max_attr_dim <= 0:
            return None
        bs, k = topk_labels.shape
        first_attr = next(iter(attr_preds.values()))
        out = torch.zeros((bs, k, self.max_attr_dim), device=first_attr.device, dtype=first_attr.dtype)
        idx = topk_idx.squeeze(-1).long()
        for cls_id, dims in self.attr_dims.items():
            cls_key = str(cls_id)
            if cls_key not in attr_preds:
                continue
            cls_attr = attr_preds[cls_key]
            c = cls_attr.shape[1]
            idx_exp = idx.unsqueeze(1).expand(-1, c, -1)
            gathered = cls_attr.gather(2, idx_exp).permute(0, 2, 1)
            mask = topk_labels == cls_id
            if mask.any():
                out[:, :, :c] = torch.where(mask.unsqueeze(-1), gathered, out[:, :, :c])
        return out

    def forward(self, x: list[torch.Tensor]) -> dict[str, torch.Tensor] | tuple:
        """Forward pass with segmentation and attribute predictions."""
        if not self.has_attrs:
            return super().forward(x)

        preds = self.forward_head(x, **self.one2many)
        if getattr(self, "attr_mode", "dense") == "roi":
            # RoI 模式: 训练期只带出池化层特征, RoIAlign 在 loss 里按 GT 框做(loss 才拿得到 batch);
            # 多层头(attr_roi_level<0)带出全部 FPN 层
            preds["roi_feat"] = x if self.roi_level < 0 else x[self.roi_level]
        elif getattr(self, "attr_cv4", None) is not None:  # 属性分支不受 fuse 影响；防御式守卫
            preds["attr"] = self._forward_attr(x, self.attr_cv4)
        proto = self.proto(x)

        if getattr(self, "one2one_cv2", None) is not None:  # 构造期结构检查建 one2one 分支
            x_detach = [xi.detach() for xi in x] if self.training else x  # detach keeps one2one out of the backbone
            one2one = self.forward_head(x_detach, **self.one2one)
            if getattr(self, "attr_mode", "dense") == "roi":
                one2one["roi_feat"] = x if self.roi_level < 0 else x[self.roi_level]  # 属性特征不 detach: RoI 头的梯度回传 backbone
            else:
                x_attr_o2o = (x_detach if getattr(self, "attr_one2one_detach", True) else x) if self.training else x
                one2one["attr"] = self._forward_attr(x_attr_o2o, self.one2one_attr_cv4)
            preds = {"one2many": preds, "one2one": one2one}

        if isinstance(preds, dict):
            if "one2one" in preds:
                preds["one2many"]["proto"] = proto
                preds["one2one"]["proto"] = (
                    tuple(p.detach() for p in proto) if isinstance(proto, tuple) else proto.detach()
                )  # one2one 分支不回传 proto 梯度
            else:
                preds["proto"] = proto

        if self.training:
            return preds

        if self.end2end:
            branch = preds["one2one"]
            scores = branch["scores"].sigmoid()
            scores_perm = scores.permute(0, 2, 1)
            topk_scores, topk_labels, topk_idx = self.get_topk_index(scores_perm, self.max_det)
            dbox = self._get_decode_boxes(branch)
            boxes = self._gather(dbox.permute(0, 2, 1), topk_idx)
            y = torch.cat([boxes, topk_scores, topk_labels], dim=-1)  # [B, 300, 6]

            topk_labels_long = topk_labels.squeeze(-1).long()
            if getattr(self, "attr_mode", "dense") == "roi":
                # RoI 模式: 每个 top-k 框在池化层上裁块, 一个头出一份 logits(训练/部署同一份权重)
                feat_in = x if self.roi_level < 0 else x[self.roi_level]
                attr_topk = self.roi_logits(self.roi_pool(feat_in, boxes))
            else:
                attr_topk = self._gather_attr_topk(branch["attr"], topk_idx, topk_labels_long)
            branch["attr_topk"] = attr_topk
            # mask 系数按同一 topk 索引 gather：[B, nm, N] -> [B, 300, nm]
            coeff_topk = self._gather(branch["mask_coefficient"].permute(0, 2, 1), topk_idx)
            branch["mask_coeff_topk"] = coeff_topk

            if self.export:
                return (y, attr_topk, coeff_topk, proto)
            return y, preds

        # 非 end2end 兜底对齐 Segment26：((_inference 输出, proto), preds)
        branch = preds["one2one"] if "one2one" in preds else preds
        y = self._inference(branch)
        return ((y, proto), preds)

    def attr_bias_init(self):
        """属性分支末层 bias 零初始化（attr_cv4 / one2one_attr_cv4 / roi_head），不触碰检测/mask 头."""
        branches = []
        if getattr(self, "attr_cv4", None) is not None:
            branches += list(self.attr_cv4.values())
        if getattr(self, "one2one_cv2", None) is not None and getattr(self, "one2one_attr_cv4", None) is not None:
            branches += list(self.one2one_attr_cv4.values())
        for branch in branches:
            for conv_seq in branch:
                conv_seq[-1].bias.data[:] = 0.0
        if getattr(self, "roi_head", None) is not None:
            if hasattr(self.roi_head, "fc2"):  # 多层头: 只零初始化输出层
                nn.init.zeros_(self.roi_head.fc2.weight)
                nn.init.zeros_(self.roi_head.fc2.bias)
            else:
                nn.init.zeros_(self.roi_head.fc.weight)
                nn.init.zeros_(self.roi_head.fc.bias)

    def bias_init(self):
        """Initialize biases for detection, mask-coefficient and attribute heads."""
        super().bias_init()
        if self.has_attrs:
            # 属性每个正样本锚点必有标签, 无 cls 头的稀疏目标先验, 直接零初始化
            self.attr_bias_init()

