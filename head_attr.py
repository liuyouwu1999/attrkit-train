# Ultralytics YOLO, AGPL-3.0 License - https://ultralytics.com/license
"""Attribute detection head module for YOLO26 models.

版本说明：本仓的门禁与锚点针对 ultralytics==8.4.225；文件内提到的 8.4.8/8.4.211
等为升级过程中的历史适配记录。

8.4.211 适配(自 8.4.8 fork 同步):
- end2end 语义变更: 由构建期布尔改为推理期 property 分支选择器(构造参数 end2end 只决定
  one2one_cv2/one2one_cv3 结构是否创建, 推理走哪侧由 _end2end 决定, val/exporter 通过
  setter 设置, 默认 False); 故结构相关分支(one2one_cv4 创建/attr bias 初始化/训练期
  one2one dict 构建)改查 one2one_cv2 结构, 仅推理分支选择保留 self.end2end property.
- fuse 删除规则变更: 8.4.211 fuse() 按 `one2one_* -> 去前缀` 规则会把 cv4 一并置 None
  (8.4.8 只删 cv2/cv3), one2many 属性行因此加 cv4 is not None 守卫, 否则 fuse 后
  dry-run/trace 即崩.
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn

from ultralytics.utils import LOGGER

from .conv import Conv
from .head import Detect


ROI_PAD = 0.1  # RoI 裁块前每边外扩比例（训练/部署同一路径，离线训头必须同值）


def roi_align_export(feat: torch.Tensor, boxes: torch.Tensor, out_size: int, spatial_scale: float, ratio: int = 2) -> torch.Tensor:
    """RoIAlign that exports to ONNX without torchvision.

    feat: (B, C, H, W); boxes: (B, R, 4) xyxy in input-image pixels; returns (B, R, C, out, out).
    Implemented as bilinear grid_sample on a fixed sampling grid (ratio x ratio samples per bin,
    averaged), so the exported graph holds standard ONNX ops only (GridSample is opset 16+).
    Numerically identical to torchvision.ops.roi_align(aligned=True, sampling_ratio=ratio)
    (checked: max abs diff 1e-5).
    """
    b, c, h, w = feat.shape
    r = boxes.shape[1]
    dev, dt = feat.device, feat.dtype
    s = out_size * ratio
    # bin-center offsets in RoI-normalized units [0, 1): (s,) = (j + 0.5) / s
    t = (torch.arange(s, device=dev, dtype=dt) + 0.5) / s
    # RoI-normalized sample grid (s, s, 2): (x_norm, y_norm) in [0, 1]
    gx_n, gy_n = torch.meshgrid(t, t, indexing="xy")  # both (s, s)
    x0, y0, x1, y1 = boxes.unbind(-1)
    rw, rh = (x1 - x0).clamp(min=1e-3), (y1 - y0).clamp(min=1e-3)
    # RoI-normalized -> feature-pixel coords (B, R, s, s), then to the (-1, 1) canvas
    px = (x0 * spatial_scale).view(b, r, 1, 1) + gx_n.view(1, 1, s, s) * (rw * spatial_scale).view(b, r, 1, 1) - 0.5
    py = (y0 * spatial_scale).view(b, r, 1, 1) + gy_n.view(1, 1, s, s) * (rh * spatial_scale).view(b, r, 1, 1) - 0.5
    gx = px / max(w - 1, 1) * 2 - 1
    gy = py / max(h - 1, 1) * 2 - 1
    # grid_sample wants (B, H_out, W_out, 2): fold the RoI axis into H_out
    grid = torch.stack([gx, gy], -1).view(b, r * s, s, 2)
    sampled = torch.nn.functional.grid_sample(feat, grid, mode="bilinear", align_corners=True)  # (B, C, R*S, S)
    # H_out = R * (out_size * ratio): RoI slowest, then bin, then the ratio samples within a bin
    pooled = sampled.view(b, c, r, out_size, ratio, out_size, ratio).mean((4, 6))
    return pooled.permute(0, 2, 1, 3, 4).contiguous()


class RoIAttributeHead(nn.Module):
    """Per-box attribute head on RoI-pooled features.

    The dense cv4 head judges a target from the few feature cells it happens to cover on the
    detection feature maps; this head pools the box region into a fixed grid first, so every
    target, small or large, is read at the same resolution — the same inductive bias as a
    crop classifier, inside the detector.
    """

    def __init__(self, c_in: int, attr_dim: int, roi_size: int = 7):
        super().__init__()
        hid = max(c_in // 2, 64)
        self.body = nn.Sequential(
            nn.Conv2d(c_in, hid, 3, padding=1, bias=False),
            nn.BatchNorm2d(hid),
            nn.SiLU(),
            nn.Conv2d(hid, hid, 3, padding=1, bias=False),
            nn.BatchNorm2d(hid),
            nn.SiLU(),
        )
        self.fc = nn.Linear(hid * roi_size * roi_size, attr_dim)
        nn.init.zeros_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def forward(self, pooled: torch.Tensor) -> torch.Tensor:
        """pooled: (B, R, C, S, S) -> logits (B, R, attr_dim)；4D (N, C, S, S) 直接返回 (N, attr_dim)。"""
        if pooled.dim() == 5:
            b, r = pooled.shape[:2]
            z = self.body(pooled.reshape(b * r, *pooled.shape[2:]))
            return self.fc(z.flatten(1)).view(b, r, -1)
        return self.fc(self.body(pooled).flatten(1))


class MultiRoIAttributeHead(nn.Module):
    """多层 RoI 属性头：每个 FPN 层一座小塔（两层卷积+BN+SiLU），拼接过两层 MLP。

    与 attr_stage2 离线训出的属性头逐层同构，支持把离线训好的权重
    load_state_dict 直接移植。attr_roi_level<0 时启用（单层用 RoIAttributeHead）。
    """

    def __init__(self, c_ins, attr_dim, roi_size=7, hid=64, mlp=256):
        super().__init__()
        self.c_ins = list(c_ins)
        self.roi_size = roi_size
        self.towers = nn.ModuleDict({
            f"l{i}": self._tower(c, hid) for i, c in enumerate(self.c_ins)
        })
        self.fc1 = nn.Linear(len(self.c_ins) * hid * roi_size * roi_size, mlp)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(mlp, attr_dim)

    @staticmethod
    def _tower(c_in, hid):
        return nn.Sequential(
            nn.Conv2d(c_in, hid, 3, padding=1, bias=False), nn.BatchNorm2d(hid), nn.SiLU(),
            nn.Conv2d(hid, hid, 3, padding=1, bias=False), nn.BatchNorm2d(hid), nn.SiLU())

    def forward(self, pooled):
        """5D (B, R, sum(C), S, S) -> (B, R, attr_dim)；4D (N, sum(C), S, S) -> (N, attr_dim)。"""
        fold = pooled.dim() == 5
        if fold:
            b, r, c_tot, s = pooled.shape[:4]
            pooled = pooled.reshape(b * r, c_tot, s, s)
        zs, ch = [], 0
        for i, ci in enumerate(self.c_ins):
            zs.append(self.towers[f"l{i}"](pooled[:, ch:ch + ci]).flatten(1))
            ch += ci
        out = self.fc2(self.act(self.fc1(torch.cat(zs, 1))))
        return out.view(b, r, -1) if fold else out


class DetectWithAttributes(Detect):
    """YOLO Detect head with per-class attribute prediction."""

    def __init__(
        self,
        nc: int = 80,
        reg_max: int = 16,
        end2end: bool = False,
        ch: tuple = (),
        attributes: dict | None = None,
        attr_dims: dict | None = None,
    ):
        """Initialize detection head with attribute prediction.

        Args:
            nc (int): Number of classes.
            reg_max (int): DFL bins (YOLO26 uses reg_max=1).
            end2end (bool): Whether to use end-to-end detection.
            ch (tuple): Channel sizes from backbone feature maps.
            attributes (dict): Attribute config {class_id: {attr_name: [val1, ...]}}.
            attr_dims (dict): Precomputed dims {class_id: [dim1, dim2, ...]}.
        """
        super().__init__(nc, reg_max, end2end, ch)

        self.ch = ch
        self.attributes = attributes or {}
        if self.attributes and attr_dims is None:
            self.attr_dims = self._compute_attr_dims(self.attributes)
        else:
            self.attr_dims = attr_dims or {}
        self.has_attrs = len(self.attr_dims) > 0
        # one2one 属性分支输入是否 detach(检测 one2one 分支持续 detach 不变; 仅属性分支可配)
        self.attr_one2one_detach = True
        self.attr_dim_sums = {cls_id: sum(dims) for cls_id, dims in self.attr_dims.items()}
        self.max_attr_dim = max(self.attr_dim_sums.values()) if self.attr_dim_sums else 0
        # 属性头形态: "dense" = 逐锚点 cv4(默认, 旧 checkpoint 兼容); "roi" = RoI 特征头(S1)
        self.attr_mode = "dense"

        if not self.has_attrs:
            return

        self._init_cv4_branches(ch)
        if getattr(self, "one2one_cv2", None) is not None:  # 结构检查: 8.4.211 end2end 是推理期 property, 构造期恒 False
            self.one2one_cv4 = copy.deepcopy(self.cv4)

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

    def _init_cv4_branches(self, ch: tuple) -> None:
        """Initialize cv4 attribute prediction branches."""
        self.attr_dim_sums = {cls_id: sum(dims) for cls_id, dims in self.attr_dims.items()}
        self.max_attr_dim = max(self.attr_dim_sums.values()) if self.attr_dim_sums else 0
        self.cv4 = nn.ModuleDict()
        for cls_id, dims in self.attr_dims.items():
            total_attrs = sum(dims)
            c4 = max(ch[0] // 2, total_attrs * 2, 32)
            self.cv4[str(cls_id)] = nn.ModuleList(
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
            self.cv4.to(device=ref.device, dtype=ref.dtype)
        except Exception:
            pass

    def _switch_to_roi(self) -> None:
        """S1: swap the dense cv4 branches for a RoI-pooled attribute head.

        attr_roi_level<0 时启用多层头（每个 FPN 层一座塔）。
        """
        self.attr_mode = "roi"
        self.cv4 = None
        if hasattr(self, "one2one_cv4"):
            self.one2one_cv4 = None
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
        # Match dtype/device with the detection head (important for AMP), same as _init_cv4_branches
        try:
            ref = self.cv2[0][0].conv.weight
            self.roi_head.to(device=ref.device, dtype=ref.dtype)
        except Exception:
            pass

    def apply_attribute_config(self, attributes: dict) -> bool:
        """按 data yaml 属性配置初始化或保留 cv4 分支.

        Returns:
            True = 本次重建了分支(fresh 训练, 已做 attr bias 零初始化; 无属性->无属性的
                  fresh 初始化也返回 True);
            False = 配置未变, 保留现有权重(从属性 checkpoint resume/微调不丢已训练的 cv4).
        注意: 有属性->无属性时仅置 has_attrs=False, 旧 cv4 留在模块树(forward 已旁路,
        仅权重文件偏大), 不做清理.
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
                self._init_cv4_branches(self.ch)
                if getattr(self, "one2one_cv2", None) is not None:
                    self.one2one_cv4 = copy.deepcopy(self.cv4)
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
            if getattr(self, "attr_mode_req", "dense") == "roi":
                self._switch_to_roi()
                return True
            self._init_cv4_branches(self.ch)
            if getattr(self, "one2one_cv2", None) is not None:  # 结构检查: 8.4.211 end2end 是推理期 property, 构造期恒 False
                self.one2one_cv4 = copy.deepcopy(self.cv4)
            self.attr_bias_init()
        return True

    def _forward_attr(self, x: list[torch.Tensor], cv4: nn.ModuleDict) -> dict[str, torch.Tensor]:
        """Run attribute branches and return dict {cls_id: [N, sum(dims), L]}."""
        attr_preds = {}
        for cls_id, attr_branch in cv4.items():
            attr_feats = []
            for i in range(self.nl):
                feat = attr_branch[i](x[i])
                bs, c, h, w = feat.shape
                attr_feats.append(feat.view(bs, c, h * w))
            attr_preds[cls_id] = torch.cat(attr_feats, 2)
        return attr_preds

    def roi_pool(self, feat, boxes: torch.Tensor) -> torch.Tensor:
        """RoI mode helper: pool boxes (B, R, 4) xyxy in input pixels off feature map(s).

        feat 为 list 时逐层池化后沿通道拼接 (B, R, sum(C), S, S)。裁块前每边外扩
        ROI_PAD（GT/检测框是紧框，外扩保留判型上下文；离线训头必须同值）。
        """
        from ultralytics.nn.modules.head_attr import roi_align_export as _rae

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
            return torch.cat(pooled, 2)
        stride = float(self.stride[self.roi_level])
        return roi_align_export(feat, boxes, self.roi_size, 1.0 / stride)

    def roi_logits(self, pooled: torch.Tensor) -> torch.Tensor:
        """RoI mode helper: pooled (B, R, C, S, S) -> attribute logits (B, R, max_attr_dim)."""
        return self.roi_head(pooled)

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

    def forward(self, x: list[torch.Tensor]) -> dict[str, torch.Tensor] | torch.Tensor | tuple:
        """Forward pass with attribute predictions."""
        if not self.has_attrs:
            return super().forward(x)

        preds = self.forward_head(x, **self.one2many)
        if getattr(self, "attr_mode", "dense") == "roi":
            # RoI 模式: 训练期只带出池化层特征, RoIAlign 在 loss 里按 GT 框做(loss 才拿得到 batch);
            # 多层头(attr_roi_level<0)带出全部 FPN 层
            preds["roi_feat"] = x if self.roi_level < 0 else x[self.roi_level]
        elif self.cv4 is not None:  # fuse 守卫: 8.4.211 fuse(end2end=True) 按 one2one_* 去前缀规则会把 cv4 一并置 None
            preds["attr"] = self._forward_attr(x, self.cv4)

        if getattr(self, "one2one_cv2", None) is not None:  # 结构检查建 one2one 分支(训练期双头, 推理选择交给 end2end property)
            x_detach = [xi.detach() for xi in x] if self.training else x  # detach keeps one2one out of the backbone(对齐 8.4.211 父类: 训练期 detach, 推理期喂原特征)
            one2one = self.forward_head(x_detach, **self.one2one)
            if getattr(self, "attr_mode", "dense") == "roi":
                one2one["roi_feat"] = x if self.roi_level < 0 else x[self.roi_level]  # 属性特征不 detach: RoI 头的梯度回传 backbone
            else:
                x_attr_o2o = (x_detach if getattr(self, "attr_one2one_detach", True) else x) if self.training else x  # getattr: 旧 pickled checkpoint 无此属性, 回退默认 True; 推理期对齐父类喂原特征
                one2one["attr"] = self._forward_attr(x_attr_o2o, self.one2one_cv4)
            preds = {"one2many": preds, "one2one": one2one}

        if self.training:
            return preds

        if self.end2end:
            scores = preds["one2one"]["scores"].sigmoid()
            scores_perm = scores.permute(0, 2, 1)
            topk_scores, topk_labels, topk_idx = self.get_topk_index(scores_perm, self.max_det)
            dbox = self._get_decode_boxes(preds["one2one"])
            # 8.4.211 get_topk_index 返回 (bs, k) 二维索引(旧版为 (bs, k, 1)), 用父类 _gather 收敛到 (bs, k, 4)
            boxes = self._gather(dbox.permute(0, 2, 1), topk_idx)
            y = torch.cat([boxes, topk_scores, topk_labels], dim=-1)

            topk_labels_long = topk_labels.squeeze(-1).long()
            if getattr(self, "attr_mode", "dense") == "roi":
                # RoI 模式: 每个 top-k 框裁块出一份 logits(训练/部署同一份权重)
                feat_in = x if self.roi_level < 0 else x[self.roi_level]
                attr_topk = self.roi_logits(self.roi_pool(feat_in, boxes))
            else:
                attr_topk = self._gather_attr_topk(preds["one2one"]["attr"], topk_idx, topk_labels_long)
            preds["one2one"]["attr_topk"] = attr_topk

            if self.export:
                return (y, attr_topk) if attr_topk is not None else (y,)
            return y, preds

        # else 兜底对齐 8.4.211 父类: preds 可能为嵌套 dict(双头未选 end2end)或 flat(无 one2one 头/已 fuse 删一侧)
        y = self._inference(preds["one2many"] if "one2one" in preds else preds)
        return y if self.export else (y, preds)

    def attr_bias_init(self):
        """属性分支末层 bias 零初始化(cv4 与 one2one_cv4), 不触碰检测头."""
        branches = []
        if getattr(self, "cv4", None) is not None:
            branches += list(self.cv4.values())
        if getattr(self, "one2one_cv2", None) is not None and getattr(self, "one2one_cv4", None) is not None:  # 结构检查: bias 初始化在构造期, 此时 end2end property 恒 False
            branches += list(self.one2one_cv4.values())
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
        """Initialize biases for detection and attribute heads."""
        super().bias_init()
        if self.has_attrs:
            # 属性每个正样本锚点必有标签, 无 cls 头的稀疏目标先验, 直接零初始化
            self.attr_bias_init()
