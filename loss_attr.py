# Ultralytics YOLO, AGPL-3.0 License - https://ultralytics.com/license
"""Attribute detection loss functions for YOLO26 models.

版本说明：本仓的门禁与锚点针对 ultralytics==8.4.225；文件内提到的 8.4.8/8.4.211
等为升级过程中的历史适配记录。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ultralytics.utils.loss import SegmentLoss26, v8DetectionLoss
from ultralytics.utils.tal import TaskAlignedAssigner, make_anchors
from ultralytics.utils.torch_utils import interpolate_bilinear


class v8DetectionAttributeLoss(v8DetectionLoss):
    """Detection loss with per-class attribute prediction."""

    def __init__(self, model, tal_topk: int = 10, tal_topk2: int | None = None, attr_assign: tuple | None = None):
        super().__init__(model, tal_topk, tal_topk2)
        self.loss_names = (*self.loss_names, "attr_loss")
        m = model.model[-1]
        self.head = m
        self.attr_dims = getattr(m, "attr_dims", {})
        self.has_attrs = len(self.attr_dims) > 0
        self.attr_priors = getattr(m, "attr_priors", None)
        if self.has_attrs:
            self.attr_gamma = getattr(self.hyp, "attr_gamma", 2.0)
            self.attr_alpha = getattr(self.hyp, "attr_alpha", 0.25)
            self.attr_cb_beta = getattr(self.hyp, "attr_cb_beta", 0.0)
            self.attr_logit_adj_tau = getattr(self.hyp, "attr_logit_adj_tau", 0.0)
        # S2: 属性分支独立分配 (topk, topk2); None = 复用检测分配(原行为)
        self.attr_assign = attr_assign
        if attr_assign is not None and self.has_attrs and getattr(m, "attr_mode", "dense") != "roi":
            self.attr_assigner = TaskAlignedAssigner(
                topk=attr_assign[0], num_classes=self.nc, alpha=0.5, beta=6.0, topk2=attr_assign[1]
            )

    def loss(self, preds: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute detection + attribute loss for a single branch."""
        batch_size = preds["boxes"].shape[0]
        (fg_mask, target_gt_idx, _, _, _), det_loss, det_loss_items = self.get_assigned_targets_and_loss(preds, batch)
        det_loss_total = det_loss.sum() * batch_size

        attr_loss = torch.tensor(0.0, device=self.device)
        attr_weight = getattr(self.hyp, "attr", 0.5)
        attr_preds = preds.get("attr", {}) if self.has_attrs else {}
        roi_mode = self.has_attrs and "roi_feat" in preds

        if roi_mode:
            # RoI 模式: 逐 GT 框池化 P3 特征 -> 属性 logits, 一个 GT 一次交叉熵
            attr_loss = self._roi_attribute_loss(preds["roi_feat"], batch)
            total_loss = det_loss_total + attr_loss * batch_size * attr_weight
        elif self.has_attrs and isinstance(attr_preds, dict) and attr_preds:
            if self.attr_assign is not None:
                fg_mask, target_gt_idx = self._attr_assign(preds, batch)
            attr_loss = self._calculate_attribute_loss(attr_preds, batch, target_gt_idx, fg_mask)
            total_loss = det_loss_total + attr_loss * batch_size * attr_weight
        else:
            total_loss = det_loss_total
        det_items = dict(det_loss_items)  # 8.4.211 base 返回 dict(zip(loss_names, ...))
        self._last_attr_term = None
        if roi_mode or (self.has_attrs and isinstance(attr_preds, dict) and attr_preds):
            det_items["attr_loss"] = (attr_loss * attr_weight).detach()
            # undamped attribute term with gradient, for E2EAttrLoss(attr_no_decay=True)
            self._last_attr_term = attr_loss * batch_size * attr_weight
        else:
            det_items["attr_loss"] = torch.tensor(0.0, device=self.device)
        return total_loss, det_items

    def _padded_gt(self, roi_feat, batch: dict):
        """GT padded to (B, max_objs, ...) in input-image pixels, plus a per-image object mask.

        roi_feat 为多层头时是 FPN 层 list，取首层推导输入尺寸（各层同源 letterbox）。
        """
        if isinstance(roi_feat, (list, tuple)):
            ref, stride_idx = roi_feat[0], 0
        else:
            ref, stride_idx = roi_feat, self.head.roi_level
        b = ref.shape[0]
        dtype = ref.dtype
        imgsz = torch.tensor(ref.shape[2:], device=self.device, dtype=dtype) * self.head.stride[stride_idx]
        targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
        targets = self.preprocess(targets.to(self.device), b, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes = targets.split((1, 4), 2)  # cls, xyxy
        pad = (0, 1)
        gt_attrs = batch["attributes"]
        if gt_attrs.ndim == 1:
            gt_attrs = gt_attrs.unsqueeze(-1)
        max_objs = gt_bboxes.shape[1]
        attr_padded = torch.full((b, max_objs, gt_attrs.shape[1]), -1, dtype=torch.long, device=self.device)
        for i in range(b):
            rows = batch["batch_idx"].view(-1) == i
            k = int(rows.sum())
            if k:
                attr_padded[i, :k] = gt_attrs[rows].long()
        valid = gt_bboxes.sum(2).gt(0.0)  # (B, max_objs)
        return gt_bboxes, gt_labels.squeeze(-1).long(), attr_padded, valid

    def _roi_attribute_loss(self, roi_feat: torch.Tensor, batch: dict) -> torch.Tensor:
        """RoI mode: pool each GT box off the P3 map and classify it; one CE per GT."""
        if "attributes" not in batch or batch["attributes"].numel() == 0:
            return torch.tensor(0.0, device=self.device)
        gt_bboxes, gt_labels, gt_attrs, valid = self._padded_gt(roi_feat, batch)
        if not valid.any():
            return torch.tensor(0.0, device=self.device)
        pooled = self.head.roi_pool(roi_feat, gt_bboxes)  # (B, R, C, S, S)
        logits = self.head.roi_logits(pooled)  # (B, R, max_attr_dim), one flat slice per class
        total_loss, total_count = 0.0, 0
        for cls_id, dims in self.attr_dims.items():
            cls_mask = valid & (gt_labels == cls_id)
            if not cls_mask.any():
                continue
            cls_logits = logits[cls_mask][:, : sum(dims)]
            cls_gt = gt_attrs[cls_mask]
            offset = 0
            for attr_idx, attr_dim in enumerate(dims):
                if attr_idx >= cls_gt.shape[1]:
                    break
                gt_vals = cls_gt[:, attr_idx]
                keep = (gt_vals >= 0) & (gt_vals < attr_dim)
                if not keep.any():
                    continue
                ce = F.cross_entropy(cls_logits[keep, offset : offset + attr_dim], gt_vals[keep].long(), reduction="none")
                if self.attr_gamma > 0:
                    pt = torch.softmax(cls_logits[keep, offset : offset + attr_dim], dim=1).gather(1, gt_vals[keep].long().unsqueeze(1)).squeeze(1)
                    alpha_t = self.attr_alpha if (self.attr_alpha is not None and self.attr_alpha >= 0) else 1.0
                    ce = ce * (alpha_t * torch.pow(1.0 - pt, self.attr_gamma))
                total_loss += ce.sum()
                total_count += int(keep.sum())
                offset += attr_dim
        return total_loss / total_count if total_count > 0 else torch.tensor(0.0, device=self.device)

    def _attr_assign(self, preds: dict, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """S2: run a dedicated TaskAlignedAssigner for the attribute branch."""
        pred_scores, pred_distri = preds["scores"], preds["boxes"]
        anchor_points, stride_tensor = make_anchors(preds["feats"], self.stride, 0.5)
        dtype = pred_scores.dtype
        batch_size = pred_scores.shape[0]
        imgsz = torch.tensor(preds["feats"][0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]
        targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
        targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes = targets.split((1, 4), 2)
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt(0.0)
        pred_bboxes = self.bbox_decode(anchor_points, pred_distri.permute(0, 2, 1).contiguous())
        pred_scores = pred_scores.permute(0, 2, 1).contiguous()
        _, _, _, fg_mask, target_gt_idx = self.attr_assigner(
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )
        return fg_mask, target_gt_idx

    def _calculate_attribute_loss(
        self,
        attr_preds: dict,
        batch: dict,
        target_gt_idx: torch.Tensor | None = None,
        fg_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Calculate attribute loss using assigned anchors."""
        attr_loss = torch.tensor(0.0, device=self.device, dtype=torch.float32)

        if "attributes" not in batch or batch["attributes"].numel() == 0:
            return attr_loss
        if target_gt_idx is None or fg_mask is None or not fg_mask.any():
            return attr_loss

        gt_attrs = batch["attributes"]
        gt_cls = batch["cls"]
        batch_idx = batch["batch_idx"].long().flatten()
        batch_size = fg_mask.shape[0]

        if gt_attrs.ndim == 1:
            gt_attrs = gt_attrs.unsqueeze(-1)
        if gt_cls.ndim == 1:
            gt_cls = gt_cls.unsqueeze(-1)

        num_objs = batch_idx.shape[0]
        if gt_attrs.shape[0] != num_objs:
            if gt_attrs.numel() == num_objs:
                gt_attrs = gt_attrs.view(num_objs, -1)
            else:
                return attr_loss
        if gt_cls.shape[0] != num_objs:
            if gt_cls.numel() == num_objs:
                gt_cls = gt_cls.view(num_objs, -1)
            else:
                return attr_loss

        gt_cls = gt_cls.squeeze(-1).long()

        counts = torch.unique(batch_idx, return_counts=True)[1]
        max_objs = counts.max() if counts.numel() else 0
        max_attrs = gt_attrs.shape[1] if gt_attrs.ndim > 1 else 1
        batched_attrs = torch.full((batch_size, max_objs, max_attrs), -1, dtype=torch.long, device=self.device)
        batched_cls = torch.full((batch_size, max_objs), -1, dtype=torch.long, device=self.device)

        for i in range(batch_size):
            mask = batch_idx == i
            objs_i = gt_attrs[mask]
            cls_i = gt_cls[mask]
            if len(objs_i) > 0:
                batched_attrs[i, : len(objs_i)] = objs_i
                batched_cls[i, : len(cls_i)] = cls_i

        target_gt_idx_expanded = target_gt_idx.unsqueeze(-1)
        selected_attrs = batched_attrs.gather(1, target_gt_idx_expanded.expand(-1, -1, max_attrs))
        selected_cls = batched_cls.gather(1, target_gt_idx)

        fg_attrs = selected_attrs[fg_mask]
        fg_cls = selected_cls[fg_mask]

        total_loss = 0.0
        total_count = 0

        for cls_id_str, attr_pred in attr_preds.items():
            cls_id = int(cls_id_str)
            if cls_id not in self.attr_dims:
                continue

            dims = self.attr_dims[cls_id]
            cls_fg_mask = fg_cls == cls_id
            if not cls_fg_mask.any():
                continue

            cls_fg_attrs = fg_attrs[cls_fg_mask]

            bs, total_dim, num_anchors = attr_pred.shape
            attr_pred_flat = attr_pred.permute(0, 2, 1).reshape(-1, total_dim)
            fg_pred = attr_pred_flat[fg_mask.flatten()]
            cls_fg_pred = fg_pred[cls_fg_mask]

            attr_pred_splits = torch.split(cls_fg_pred, dims, dim=1)
            for attr_idx, (attr_dim, pred_logits) in enumerate(zip(dims, attr_pred_splits)):
                if attr_idx >= max_attrs:
                    break
                gt_vals = cls_fg_attrs[:, attr_idx]
                valid_mask = (gt_vals >= 0) & (gt_vals < attr_dim)
                if not valid_mask.any():
                    continue

                valid_preds = pred_logits[valid_mask]
                valid_targets = gt_vals[valid_mask].long()

                weight = None
                if (
                    self.attr_priors
                    and cls_id in self.attr_priors
                    and attr_idx < len(self.attr_priors[cls_id])
                    and self.attr_priors[cls_id][attr_idx].sum() > 0
                ):
                    binc = self.attr_priors[cls_id][attr_idx].to(device=valid_preds.device, dtype=valid_preds.dtype)
                else:
                    binc = torch.bincount(valid_targets, minlength=attr_dim).float()

                if self.attr_cb_beta and self.attr_cb_beta > 0:
                    beta = self.attr_cb_beta
                    effective = 1.0 - torch.pow(beta, binc)
                    w = (1.0 - beta) / (effective + 1e-8)
                    w = torch.where(binc > 0, w, torch.zeros_like(w))
                    if w.sum() > 0:
                        w = w * (w.numel() / w.sum())
                        weight = w.to(device=valid_preds.device, dtype=valid_preds.dtype)

                if self.attr_logit_adj_tau and self.attr_logit_adj_tau > 0:
                    prior = (binc + 1.0) / (binc.sum() + float(attr_dim))
                    logit_adj = self.attr_logit_adj_tau * torch.log(prior)
                    valid_preds = valid_preds - logit_adj.to(device=valid_preds.device, dtype=valid_preds.dtype)

                ce = F.cross_entropy(valid_preds, valid_targets, reduction="none", weight=weight)
                if self.attr_gamma > 0:
                    pt = torch.softmax(valid_preds, dim=1).gather(1, valid_targets.unsqueeze(1)).squeeze(1)
                    alpha_t = self.attr_alpha if (self.attr_alpha is not None and self.attr_alpha >= 0) else 1.0
                    ce = ce * (alpha_t * torch.pow(1.0 - pt, self.attr_gamma))
                total_loss += ce.sum()
                total_count += valid_targets.numel()

        if total_count > 0:
            attr_loss = total_loss / total_count
        return attr_loss


class E2EAttrLoss:
    """E2E wrapper for attribute loss (one2many + one2one).

    Args:
        loss_fn: the per-branch loss class.
        attr_assign: (topk, topk2) for a dedicated attribute assigner (S2), or None to reuse
            the detection assignment.
        attr_no_decay: keep the attribute term at full weight instead of multiplying it by the
            one2many schedule (0.8 -> 0.1), which would shrink attribute supervision to ~5% late
            in training.
    """

    def __init__(self, model, loss_fn=v8DetectionAttributeLoss, attr_assign=None, attr_no_decay: bool = False):
        hyp = getattr(model, "args", None) or getattr(model, "hyp", None) or {}
        if attr_assign is None and isinstance(hyp, dict):
            aa = hyp.get("attr_assign")
            attr_assign = tuple(aa) if aa else None
        elif attr_assign is None and hasattr(hyp, "attr_assign") and hyp.attr_assign:
            attr_assign = tuple(hyp.attr_assign)
        if isinstance(hyp, dict):
            attr_no_decay = attr_no_decay or bool(hyp.get("attr_no_decay", False))
        else:
            attr_no_decay = attr_no_decay or bool(getattr(hyp, "attr_no_decay", False))
        self.attr_no_decay = attr_no_decay
        self.one2many = loss_fn(model, tal_topk=10, attr_assign=attr_assign)
        self.one2one = loss_fn(model, tal_topk=7, tal_topk2=1, attr_assign=attr_assign)
        self.updates = 0
        self.total = 1.0
        self.o2m = 0.8
        self.o2o = self.total - self.o2m
        self.o2m_copy = self.o2m
        self.final_o2m = 0.1

    def __call__(self, preds, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        preds = self.one2many.parse_output(preds)
        one2many, one2one = preds["one2many"], preds["one2one"]
        # attr_no_decay: detach the attribute term from the returned total so it can be re-added
        # undamped; (attr_loss * batch) is what loss() folded into the total
        loss_one2many = self.one2many.loss(one2many, batch)
        loss_one2one = self.one2one.loss(one2one, batch)
        items = {f"o2m_{k}": v for k, v in loss_one2many[1].items()}
        items.update({f"o2o_{k}": v for k, v in loss_one2one[1].items()})
        total = loss_one2many[0] * self.o2m + loss_one2one[0] * self.o2o
        if self.attr_no_decay:
            # the damped attribute term is already inside total; add (1 - w) * attr per branch so
            # the attribute term ends up at full weight (terms keep their gradient)
            for branch, w in ((self.one2many, self.o2m), (self.one2one, self.o2o)):
                term = branch._last_attr_term
                if term is not None:
                    total = total + (1 - w) * term
        return total, items

    def update(self) -> None:
        self.updates += 1
        self.o2m = self.decay(self.updates)
        self.o2o = max(self.total - self.o2m, 0)

    def decay(self, x) -> float:
        return max(1 - x / max(self.one2one.hyp.epochs - 1, 1), 0) * (self.o2m_copy - self.final_o2m) + self.final_o2m


class v8SegmentationAttributeLoss(SegmentLoss26, v8DetectionAttributeLoss):
    """YOLO26 分割 + 逐实例属性损失：SegmentLoss26 的 box/seg/cls/dfl/sem + 属性交叉熵。

    [attrkit-train modification 2026-12-08] seg spike；dense 与 RoI 两种属性头形态
    均支持（RoI 与 DetectWithAttributes 的 _roi_attribute_loss 共用实现）。

    MRO：SegmentLoss26 提供 mask 感知分配器（SegTaskAlignedAssigner）与
    get_assigned_targets_and_loss；v8DetectionAttributeLoss 提供属性超参初始化、
    _calculate_attribute_loss、_attr_assign、_roi_attribute_loss 与独立属性分配器；
    两支 __init__ 经 super() 链都会执行。loss_names 顺序 = (box, seg, cls, dfl, attr, sem)，
    loss 向量按下标对齐。
    """

    def __init__(self, model: torch.nn.Module, tal_topk: int = 10, tal_topk2: int | None = None, attr_assign: tuple | None = None):
        super().__init__(model, tal_topk, tal_topk2)  # SegmentLoss26 链（含 v8DetectionAttributeLoss 的属性初始化）
        # SegmentLoss26.__init__ 签名不含 attr_assign，属性独立分配器在此补建
        self.attr_assign = attr_assign
        if attr_assign is not None and self.has_attrs and getattr(self.head, "attr_mode", "dense") != "roi":
            self.attr_assigner = TaskAlignedAssigner(
                topk=attr_assign[0], num_classes=self.nc, alpha=0.5, beta=6.0, topk2=attr_assign[1]
            )

    def loss(self, preds: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute detection + segmentation + attribute loss for a single branch."""
        batch_size = preds["boxes"].shape[0]
        (fg_mask, target_gt_idx, target_bboxes, _, _), det_loss, _det_items = self.get_assigned_targets_and_loss(preds, batch)

        loss = torch.zeros(6, device=self.device)  # box, seg, cls, dfl, attr, semantic
        pred_masks = preds["mask_coefficient"].permute(0, 2, 1).contiguous()
        proto_raw = preds["proto"]
        if isinstance(proto_raw, tuple) and len(proto_raw) == 2:
            proto, pred_semantic = proto_raw
        else:
            proto, pred_semantic = proto_raw, None
        loss[0], loss[2], loss[3] = det_loss[0], det_loss[1], det_loss[2]

        if fg_mask.sum():
            masks = batch["masks"].to(self.device).float()
            if tuple(masks.shape[-2:]) != tuple(proto.shape[-2:]):  # downsample
                proto = interpolate_bilinear(proto, masks.shape[-2:])
            imgsz = (
                torch.tensor(preds["feats"][0].shape[2:], device=self.device, dtype=pred_masks.dtype) * self.stride[0]
            )
            loss[1] = self.calculate_segmentation_loss(
                fg_mask, masks, target_gt_idx, target_bboxes, batch["batch_idx"].view(-1, 1), proto, pred_masks, imgsz
            )
            if pred_semantic is not None:
                sem_idx = batch["sem_masks"].to(self.device).long().unsqueeze(1)  # Nx1xHxW
                if self.overlap:
                    present = masks != 0  # NxHxW
                else:
                    batch_idx = batch["batch_idx"].view(-1)  # [total_instances]
                    present = torch.zeros(batch_size, *masks.shape[-2:], dtype=torch.bool, device=self.device)
                    for i in range(batch_size):
                        instance_mask_i = masks[batch_idx == i]  # [num_instances_i, H, W]
                        if len(instance_mask_i):
                            present[i] = instance_mask_i.sum(dim=0) != 0
                # One-hot targets zeroed at uncovered pixels, without F.one_hot's int64 NxHxWxC intermediate
                sem_masks = torch.zeros(sem_idx.shape[0], self.nc, *sem_idx.shape[2:], device=self.device)
                sem_masks.scatter_(1, sem_idx, present.unsqueeze(1).float())  # NxCxHxW
                loss[5] = self.bcedice_loss(pred_semantic, sem_masks)
                loss[5] *= self.hyp.box  # sem gain
        else:
            # WARNING: lines below prevent Multi-GPU DDP 'unused gradient' PyTorch errors, do not remove
            loss[1] += (proto * 0).sum() + (pred_masks * 0).sum()  # inf sums may lead to nan loss
            if pred_semantic is not None:
                loss[5] += (pred_semantic * 0).sum()

        loss[1] *= self.hyp.box  # seg gain

        # 属性项：与 v8DetectionAttributeLoss.loss 同构（dense 逐锚点 / RoI 逐 GT 两形态）
        attr_weight = getattr(self.hyp, "attr", 0.5)
        if self.has_attrs and "roi_feat" in preds:
            # RoI 模式: 逐 GT 框池化 P3 特征 -> 属性 logits, 一份交叉熵, 梯度回传 backbone
            attr_loss = self._roi_attribute_loss(preds["roi_feat"], batch)
            loss[4] = attr_loss * attr_weight
            self._last_attr_term = attr_loss * batch_size * attr_weight
        else:
            loss[4] = torch.tensor(0.0, device=self.device)
            self._last_attr_term = None
            attr_preds = preds.get("attr", {}) if self.has_attrs else {}
            if self.has_attrs and isinstance(attr_preds, dict) and attr_preds:
                if self.attr_assign is not None:
                    fg_mask, target_gt_idx = self._attr_assign(preds, batch)
                attr_loss = self._calculate_attribute_loss(attr_preds, batch, target_gt_idx, fg_mask)
                loss[4] = attr_loss * attr_weight
                # undamped attribute term with gradient, for E2EAttrLoss(attr_no_decay=True)
                self._last_attr_term = attr_loss * batch_size * attr_weight

        items = dict(zip(self.loss_names, loss.detach()))
        return loss.sum() * batch_size, items
