# [attrkit-train modification 2026-12-02]
# 基于 Ultralytics 8.4.225 官方 val.py 修改（AGPL-3.0 §5(a) 声明，改动清单见 docs/modifications.md）：
# + 逐实例属性指标（attr_mAP/attr_precision/attr_recall 与逐值 AP）
# + COCO stats 链路适配（scale_preds/_coco_predictions/_coco_stats，来自上游 8.4.225）
# + plots 块按扩展键过滤（fork 兼容）
# --- 原始声明如下 ---

# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

import json
import os
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn

from ultralytics.data import build_dataloader, build_yolo_dataset, converter
from ultralytics.data.utils import get_split_fraction
from ultralytics.engine.validator import BaseValidator
from ultralytics.utils import DEFAULT_CFG, LOCAL_RANK, LOGGER, RANK, nms, ops
from ultralytics.utils.checks import check_requirements
from ultralytics.utils.metrics import ConfusionMatrix, DetMetrics, _box_intersection, _match_iou, box_iou
from ultralytics.utils.plotting import plot_images
from ultralytics.utils.torch_utils import torch_distributed_zero_first


class DetectionValidator(BaseValidator):
    """A class extending the BaseValidator class for validation based on a detection model.

    This class implements validation functionality specific to object detection tasks, including metrics calculation,
    prediction processing, and visualization of results.

    Attributes:
        is_coco (bool): Whether the dataset is COCO.
        is_lvis (bool): Whether the dataset is LVIS.
        class_map (list[int]): Mapping from model class indices to dataset class indices.
        metrics (DetMetrics): Object detection metrics calculator.
        iouv (torch.Tensor): IoU thresholds for mAP calculation.
        niou (int): Number of IoU thresholds.
        jdict (list[dict[str, Any]]): List for storing JSON detection results.

    Examples:
        >>> from ultralytics.models.yolo.detect import DetectionValidator
        >>> args = dict(model="yolo26n.pt", data="coco8.yaml")
        >>> validator = DetectionValidator(args=args)
        >>> validator()
    """

    def __init__(self, dataloader=None, save_dir=None, args=None, _callbacks: dict | None = None) -> None:
        """Initialize detection validator with necessary variables and settings.

        Args:
            dataloader (torch.utils.data.DataLoader, optional): DataLoader to use for validation.
            save_dir (Path, optional): Directory to save results.
            args (dict[str, Any], optional): Arguments for the validator.
            _callbacks (dict, optional): Dictionary of callback functions.
        """
        super().__init__(dataloader, save_dir, args, _callbacks)
        self.is_coco = False
        self.is_lvis = False
        self.class_map = None
        self._coco_cache = {}
        self.args.task = "detect"
        self.iouv = torch.linspace(0.5, 0.95, 10)  # IoU vector for mAP50-95
        self.niou = self.iouv.numel()
        self.metrics = DetMetrics()

    @staticmethod
    def _check_max_det(args, datasets: dict[str, torch.utils.data.Dataset]) -> None:
        """Warn when dataset object counts exceed max_det and raise the default limit to the observed maximum."""
        maxima = {
            split: max(
                (
                    len(label["cls"])
                    for subset in getattr(dataset, "datasets", [dataset])
                    if hasattr(subset, "labels")
                    for label in subset.labels
                    if isinstance(label, dict) and getattr(label.get("cls"), "ndim", 0) > 0
                ),
                default=0,
            )
            for split, dataset in datasets.items()
        }
        observed = max(maxima.values())
        if observed <= args.max_det:
            return

        split_counts = ", ".join(f"{split}={count}" for split, count in maxima.items())
        message = (
            f"Dataset images contain up to {observed} objects ({split_counts}), but max_det={args.max_det}. "
            "This mismatch can cap recall and produce invalid validation metrics."
            " Raising it may increase validation cost but cannot increase model or export capacity, which may cap recall."
        )
        if args.max_det == DEFAULT_CFG.max_det:
            args.max_det = observed
            message += f" Setting max_det={observed} to match the observed maximum."
        else:
            message += f" Keeping the user-specified max_det={args.max_det}."
        if RANK in {-1, 0}:
            LOGGER.warning(message)

    def preprocess(self, batch: dict[str, Any]) -> dict[str, Any]:
        """Preprocess batch of images for YOLO validation.

        Args:
            batch (dict[str, Any]): Batch containing images and annotations.

        Returns:
            (dict[str, Any]): Preprocessed batch.
        """
        batch = self.preprocess_targets(batch)
        batch["img"] = batch["img"].to(self.device, non_blocking=self.device.type not in {"cpu", "mps"})
        batch["img"] = (batch["img"].half() if self.args.quantize == 16 else batch["img"].float()) / 255
        return batch

    def init_metrics(self, model: torch.nn.Module) -> None:
        """Initialize evaluation metrics for YOLO detection validation.

        Args:
            model (torch.nn.Module): Model to validate.
        """
        if self.args.save_txt:  # labels are appended per image, drop those a previous run or epoch left in save_dir
            with torch_distributed_zero_first(LOCAL_RANK):
                if LOCAL_RANK in {-1, 0}:
                    for f in (self.save_dir / "labels").glob("*.txt"):
                        f.unlink(missing_ok=True)
        self.label_root = os.path.commonpath([Path(f).absolute().parent for f in self.dataloader.dataset.im_files])
        if not self.training:
            self._check_max_det(self.args, {self.args.split or "val": self.dataloader.dataset})
        val = self.data.get(self.args.split, "")  # validation path
        self.is_coco = (
            isinstance(val, str)
            and "coco" in val
            and (val.endswith((f"{os.sep}val2017.txt", f"{os.sep}test-dev2017.txt")))
        )
        self.is_lvis = isinstance(val, str) and "lvis" in Path(val).parts and not self.is_coco  # is LVIS
        self.class_map = converter.coco80_to_coco91_class() if self.is_coco else list(range(1, len(model.names) + 1))
        self.args.save_json |= self.args.val and (self.is_coco or self.is_lvis) and not self.training  # run final val
        self.names = model.names
        self.nc = len(model.names)
        self.end2end = getattr(model, "end2end", False)
        native_model = model.model if getattr(model, "format", None) == "pt" else model
        if self.end2end and hasattr(native_model, "set_head_attr"):
            # Class filtering needs candidates before max_det truncation.
            native_model.set_head_attr(max_det=max(self.args.max_det, 300), agnostic_nms=self.args.agnostic_nms)
        self.seen = 0
        self.jdict = []
        self.is_custom_json = self.args.save_json and self.args.task == "detect" and not (self.is_coco or self.is_lvis)
        self.gdict = getattr(self, "gdict", None) if self.is_custom_json else None
        self.build_gdict = self.is_custom_json and self.gdict is None
        self.eval_ids = list(self.dataloader.sampler) if self.is_custom_json else None
        if self.is_custom_json and self.args.tile:
            self.eval_ids = list(
                dict.fromkeys(self.dataloader.dataset.labels[i]["source_index"] for i in self.eval_ids)
            )
        self.pred_counts = []
        if self.build_gdict:
            self.gdict = {"images": [], "annotations": [], "categories": [{"id": x} for x in self.class_map]}
        self.coco_labels = None
        if (
            self.is_coco
            and Path(val).name == "val2017.txt"
            and self.args.task in {"detect", "segment", "pose"}
            and not self.args.single_cls
            and self._annotation_file.is_file()
        ):
            selected = (
                self.class_map[: self.nc]
                if self.args.classes is None
                else (self.class_map[c] for c in np.atleast_1d(self.args.classes))
            )
            key = self._annotation_file, frozenset(selected)
            if key not in self._coco_cache:
                if self.args.task == "segment" and not check_requirements(
                    "faster-coco-eval>=1.6.7", install=not self.training
                ):
                    LOGGER.warning("COCO mask decoder unavailable. Evaluating boxes and masks with YOLO text labels.")
                else:
                    labels = defaultdict(list)
                    with open(key[0], encoding="utf-8") as f:
                        for a in json.load(f)["annotations"]:
                            if a["category_id"] in key[1]:
                                labels[a["image_id"]].append(a)
                    self._coco_cache = {key: labels}
            self.coco_labels = self._coco_cache.get(key)
        self.metrics.names = model.names
        self.metrics.clear_stats()
        self.metrics.clear_image_metrics()
        self.confusion_matrix = ConfusionMatrix(names=model.names, save_matches=self.args.plots and self.args.visualize)
        self._attr_warned = False

        from ultralytics.nn.modules.head_attr import DetectWithAttributes
        from ultralytics.nn.modules.head_attr_seg import SegmentWithAttributes

        if isinstance(model, DetectWithAttributes):
            head = model
        else:
            head = None
            if hasattr(model, "model"):
                m = getattr(model, "model")
                if hasattr(m, "model") and isinstance(
                    getattr(m, "model"), (list, tuple, torch.nn.ModuleList, nn.Sequential)
                ):
                    inner = getattr(m, "model")
                    head = inner[-1] if len(inner) else None
                if isinstance(m, (list, tuple, torch.nn.ModuleList)):
                    head = m[-1] if len(m) else None
                else:
                    try:
                        children = list(m)
                        if children:
                            head = children[-1]
                    except Exception:
                        head = None
            if head is None:
                for mod in model.modules():
                    if isinstance(mod, (DetectWithAttributes, SegmentWithAttributes)):
                        head = mod
                        break

        data_attrs = self.data.get("attributes", {})
        has_data_attrs = bool(data_attrs) and any(data_attrs.values())
        head_has_attrs = isinstance(head, DetectWithAttributes) and getattr(head, "has_attrs", False)
        self._head_info = {
            "head_type": type(head).__name__ if head else None,
            "head_has_attrs": head_has_attrs,
            "attr_dims": getattr(head, "attr_dims", {}),
            "export": getattr(head, "export", None),
        }
        self._attr_head = head if isinstance(head, DetectWithAttributes) else None
        if self._attr_head is not None:
            # Ensure validation path returns attr preds (export may suppress them)
            self._attr_head.export = False

        if isinstance(head, DetectWithAttributes) and has_data_attrs and not head_has_attrs:
            head.attributes = data_attrs
            head.attr_dims = head._compute_attr_dims(data_attrs)
            head.has_attrs = True
            head._init_cv4_branches(head.ch)
            if getattr(head, "end2end", False):
                head.one2one_cv4 = deepcopy(head.cv4)
            head_has_attrs = True

        self.has_attrs = head_has_attrs or has_data_attrs
        if self.has_attrs:
            if head_has_attrs:
                self.attributes = getattr(head, "attributes", data_attrs)
                self.attr_dims = getattr(head, "attr_dims", {})
            else:
                self.attributes = data_attrs
                self.attr_dims = {int(k): [len(vv) for vv in attrs.values()] for k, attrs in data_attrs.items()}

            self.attr_stats = {
                "tp": defaultdict(int),
                "fp": defaultdict(int),
                "total": defaultdict(int),
                "conf": defaultdict(list),
                "matches": defaultdict(list),
            }

    def get_desc(self) -> str:
        """Return a formatted string summarizing class metrics of YOLO model."""
        return ("%22s" + "%11s" * 6) % ("Class", "Images", "Instances", "Box(P", "R", "mAP50", "mAP50-95)")

    def postprocess(self, preds: torch.Tensor | tuple) -> list[dict[str, torch.Tensor]]:
        """Apply Non-maximum suppression to prediction outputs and align per-detection attribute logits.

        Args:
            preds (torch.Tensor | tuple): Raw predictions from the model; attribute heads return tensors/dicts alongside
                the detection output.

        Returns:
            (list[dict[str, torch.Tensor]]): Processed predictions after NMS, where each dict contains 'bboxes', 'conf',
                'cls', 'extra' tensors and, when attributes are active, an 'attributes' mapping of detection index to
                (cls_id, [attr_logit_slices]) tuples.
        """
        attr_preds = None
        attr_topk = None
        pred_scores = None
        preds_dict = None

        if getattr(self, "_head_info", {}).get("head_type") == "SegmentWithAttributes":
            # seg 头整体旁路本文件的 attr 机制: 分割验证的属性指标走独立评估脚本,
            # 且 seg 在不同 fuse/end2end 状态下的输出形态 (raw, proto) 会被下方
            # "second 是张量即 attr_topk" 的启发式误认成属性, 产生 2 维伪 logits
            # 甚至把 proto 当 attr_topk 解码. preds 保持原样进入 NMS/掩码解码.
            attr_topk = None
            attr_preds = None
            pred_scores = None
        elif self.has_attrs and isinstance(preds, (tuple, list)):
            if len(preds) == 2:
                first, second = preds
                if torch.is_tensor(second):
                    preds, attr_topk = first, second
                elif isinstance(second, tuple):
                    if len(second) == 2 and isinstance(second[1], dict):
                        preds, preds_dict = first, second[1]
                    elif len(second) >= 1 and isinstance(second[-1], dict):
                        preds, preds_dict = first, second[-1]
                    else:
                        preds = first
                elif isinstance(second, dict):
                    preds, preds_dict = first, second
                else:
                    preds = first
            else:
                preds = preds[0]
        elif self.has_attrs and not self._attr_warned and getattr(
            self, "_head_info", {}
        ).get("head_type") != "SegmentWithAttributes":
            LOGGER.warning(f"attr postprocess: expected tuple with attr_preds, got {type(preds)}")
            self._attr_warned = True

        if preds_dict is not None:
            if self.end2end and "one2one" in preds_dict:
                attr_preds = preds_dict["one2one"].get("attr")
                pred_scores = preds_dict["one2one"].get("scores")
            elif "one2many" in preds_dict:  # 8.4.211 dual head kept but end2end not selected (e.g. NMS val)
                attr_preds = preds_dict["one2many"].get("attr")
                pred_scores = preds_dict["one2many"].get("scores")
            else:
                attr_preds = preds_dict.get("attr")
                pred_scores = preds_dict.get("scores")

        if not self.has_attrs:
            outputs = nms.non_max_suppression(
                preds,
                self.args.conf,
                self.args.iou,
                classes=None if self.args.single_cls and self.nc == 1 else self.args.classes,
                nc=0 if self.args.task == "detect" else self.nc,
                multi_label=True,
                agnostic=self.args.single_cls or self.args.agnostic_nms,
                max_det=self.args.max_det,
                end2end=self.end2end,
                rotated=self.args.task == "obb",
            )
            return [{"bboxes": x[:, :4], "conf": x[:, 4], "cls": x[:, 5], "extra": x[:, 6:]} for x in outputs]

        if self.end2end:
            outputs = nms.non_max_suppression(
                preds,
                self.args.conf,
                self.args.iou,
                classes=None if self.args.single_cls and self.nc == 1 else self.args.classes,
                nc=0 if self.args.task == "detect" else self.nc,
                multi_label=True,
                agnostic=self.args.single_cls or self.args.agnostic_nms,
                max_det=self.args.max_det,
                end2end=self.end2end,
                rotated=self.args.task == "obb",
            )
            keep_idxs = None
            keep_mask = None
            if pred_scores is not None and self._attr_head is not None:
                self._attr_head.agnostic_nms = self.args.agnostic_nms
                scores = pred_scores.sigmoid().permute(0, 2, 1)
                topk_scores, topk_labels, topk_idx = self._attr_head.get_topk_index(scores, self.args.max_det)
                conf = topk_scores.squeeze(-1)
                keep_mask = conf > self.args.conf
                if self.args.classes is not None:
                    classes = torch.tensor(self.args.classes, device=conf.device)
                    keep_mask &= (topk_labels.squeeze(-1)[..., None] == classes).any(-1)
                keep_idxs = [topk_idx[i, keep_mask[i]].squeeze(-1) for i in range(topk_idx.shape[0])]
            elif attr_topk is not None and torch.is_tensor(preds):
                conf = preds[..., 4]
                keep_mask = conf > self.args.conf
                if self.args.classes is not None:
                    classes = torch.tensor(self.args.classes, device=conf.device)
                    keep_mask &= (preds[..., 5:6] == classes).any(-1)
        else:
            outputs, keep_idxs = nms.non_max_suppression(
                preds,
                self.args.conf,
                self.args.iou,
                classes=None if self.args.single_cls and self.nc == 1 else self.args.classes,
                nc=0 if self.args.task == "detect" else self.nc,
                multi_label=True,
                agnostic=self.args.single_cls or self.args.agnostic_nms,
                max_det=self.args.max_det,
                end2end=self.end2end,
                rotated=self.args.task == "obb",
                return_idxs=True,
            )

        results = []
        for batch_idx, x in enumerate(outputs):
            if len(x) == 0:
                results.append(
                    {
                        "bboxes": x[:, :4],
                        "conf": x[:, 4:5].squeeze(-1),
                        "cls": x[:, 5:6].squeeze(-1),
                        "extra": x[:, 6:],
                        "attributes": {},
                    }
                )
                continue

            result = {"bboxes": x[:, :4], "conf": x[:, 4], "cls": x[:, 5], "extra": x[:, 6:]}
            attrs_per_det = {}
            idxs = None
            if keep_idxs is not None:
                idxs = keep_idxs[batch_idx]

            if attr_topk is not None:
                if self.end2end and keep_mask is not None:
                    attr_det = attr_topk[batch_idx][keep_mask[batch_idx]]
                else:
                    attr_det = attr_topk[batch_idx]
                max_det = min(len(result["cls"]), attr_det.shape[0])
                for det_idx in range(max_det):
                    cls_id = int(result["cls"][det_idx].item())
                    if cls_id not in self.attr_dims:
                        continue
                    dims = self.attr_dims[cls_id]
                    total = sum(dims)
                    logits = attr_det[det_idx, :total]
                    attr_list = []
                    offset = 0
                    for dim in dims:
                        attr_list.append(logits[offset : offset + dim])
                        offset += dim
                    if attr_list:
                        attrs_per_det[det_idx] = (cls_id, attr_list)
            elif attr_preds is not None and idxs is not None:
                idxs_list = idxs.tolist() if hasattr(idxs, "tolist") else list(idxs)
                max_det = min(len(result["cls"]), len(idxs_list))
                for det_idx in range(max_det):
                    anchor_idx = int(idxs_list[det_idx])
                    cls_id = int(result["cls"][det_idx].item())
                    if cls_id not in self.attr_dims or str(cls_id) not in attr_preds:
                        continue
                    logits = attr_preds[str(cls_id)][batch_idx, :, anchor_idx]
                    dims = self.attr_dims[cls_id]
                    attr_list = []
                    offset = 0
                    for dim in dims:
                        attr_list.append(logits[offset : offset + dim])
                        offset += dim
                    if attr_list:
                        attrs_per_det[det_idx] = (cls_id, attr_list)
            elif self.has_attrs and attr_preds is None and not self._attr_warned:
                LOGGER.warning("attr postprocess: missing attr_preds for attribute extraction")
                self._attr_warned = True

            result["attributes"] = attrs_per_det
            results.append(result)

        return results

    def _prepare_batch(self, si: int, batch: dict[str, Any]) -> dict[str, Any]:
        """Prepare a batch of images and annotations for validation.

        Args:
            si (int): Sample index within the batch.
            batch (dict[str, Any]): Batch data containing images and annotations.

        Returns:
            (dict[str, Any]): Prepared batch with processed annotations.
        """
        idx = batch["batch_idx"] == si
        cls = batch["cls"][idx].squeeze(-1)
        bbox = batch["bboxes"][idx]
        ori_shape = batch["ori_shape"][si]
        imgsz = batch["img"].shape[2:]
        ratio_pad = batch["ratio_pad"][si]
        if cls.shape[0]:
            bbox = ops.xywh2xyxy(bbox) * torch.tensor(imgsz, device=self.device)[[1, 0, 1, 0]]  # target boxes
        result = {
            "cls": cls,
            "bboxes": bbox,
            "ori_shape": ori_shape,
            "imgsz": imgsz,
            "ratio_pad": ratio_pad,
            "im_file": batch["im_file"][si],
        }
        if self.has_attrs and "attributes" in batch:
            result["attributes"] = batch["attributes"][idx]
        return result

    def _prepare_pred(self, pred: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Prepare predictions for evaluation against ground truth.

        Args:
            pred (dict[str, torch.Tensor]): Post-processed predictions from the model.

        Returns:
            (dict[str, torch.Tensor]): Predictions with classes set to 0 when `single_cls` is enabled.
        """
        if self.args.single_cls:
            pred["cls"] *= 0
        return pred

    def update_metrics(self, preds: list[dict[str, torch.Tensor]], batch: dict[str, Any]) -> None:
        """Update metrics with new predictions and ground truth.

        Args:
            preds (list[dict[str, torch.Tensor]]): List of predictions from the model.
            batch (dict[str, Any]): Batch data containing ground truth.
        """
        for si, pred in enumerate(preds):
            self.seen += 1
            pbatch = self._prepare_batch(si, batch)
            cls = pbatch["cls"].cpu().numpy()
            im_idx = self.eval_ids[self.seen - 1] if self.is_custom_json else None
            if self.build_gdict:
                boxes = ops.xyxy2ltwh(
                    ops.scale_boxes(pbatch["imgsz"], pbatch["bboxes"].clone(), pbatch["ori_shape"], pbatch["ratio_pad"])
                ).tolist()
                self.gdict["images"].append({"id": im_idx})
                self.gdict["annotations"].extend(
                    {
                        "id": (im_idx << 32 | i) + 1,
                        "image_id": im_idx,
                        "category_id": self.class_map[int(c)],
                        "bbox": b,
                        "area": b[2] * b[3],
                        "iscrowd": 0,
                    }
                    for i, (b, c) in enumerate(zip(boxes, cls))
                )
            predn = self._prepare_pred(pred)
            if self.is_custom_json:
                self.pred_counts.append(len(predn["cls"]))

            has_pred = len(predn["cls"]) > 0
            predn_scaled, records = predn, []
            if has_pred and (self.args.save_json or self.args.save_txt or self.coco_labels is not None):
                predn_scaled = self.scale_preds(predn, pbatch)
                if self.args.save_json:
                    first = len(self.jdict)
                    self.pred_to_json(predn_scaled, pbatch)
                    records = self.jdict[first:]
                elif self.coco_labels is not None:
                    records = DetectionValidator._coco_predictions(self, predn_scaled, pbatch)
            if self.coco_labels is not None:
                stat = self._coco_stats(records, predn_scaled, pbatch)
            else:
                stat = {
                    **self._process_batch(predn, pbatch),
                    "target_cls": cls,
                    "conf": predn["conf"].cpu().numpy(),
                    "pred_cls": predn["cls"].cpu().numpy(),
                }
            self.metrics.update_stats(
                {
                    **stat,
                    "target_img": np.unique(stat["target_cls"]),
                    "im_name": Path(pbatch["im_file"]).absolute().relative_to(self.label_root).as_posix(),
                }
            )

            # fork: 逐实例属性指标（保留自 8.4.211-attr）
            # seg 头跳过：本块按检测头的 pred_attrs 数据结构实现，分割验证走独立评估脚本；
            # 用 _attr_head（仅检测头非空）做守卫，训练后最终 val 重载/重建模型时同样生效
            if self.has_attrs and has_pred and getattr(self, "_attr_head", None) is not None:
                self._update_attribute_metrics(predn, pbatch)

            if self.args.plots:
                # fork: predn 含扩展键，混淆矩阵只取 bboxes/cls/conf（与 211-attr 一致）
                det_for_cm = {k: predn[k] for k in ("bboxes", "cls", "conf") if k in predn}
                self.confusion_matrix.process_batch(det_for_cm, pbatch, conf=self.args.conf)
                if self.args.visualize:
                    self.confusion_matrix.plot_matches(
                        batch["img"][si],
                        Path(pbatch["im_file"]).absolute().relative_to(self.label_root),
                        self.save_dir,
                        self.args.show_labels,
                        self.args.show_conf,
                    )

            if self.args.save_txt and has_pred:  # flatten the split-relative path to avoid filename collisions
                name = "_".join(Path(pbatch["im_file"]).absolute().relative_to(self.label_root).with_suffix("").parts)
                self.save_one_txt(
                    predn_scaled, self.args.save_conf, pbatch["ori_shape"], self.save_dir / "labels" / f"{name}.txt"
                )

    def finalize_metrics(self) -> None:
        """Set final values for metrics speed and confusion matrix."""
        if self.args.plots:
            for normalize in True, False:
                self.confusion_matrix.plot(save_dir=self.save_dir, normalize=normalize, on_plot=self.on_plot)
        self.metrics.speed = self.speed
        self.metrics.confusion_matrix = self.confusion_matrix
        self.metrics.save_dir = self.save_dir

    def _gather_image_metrics(self, metric) -> None:
        """Gather per-image metrics from all GPUs for a single metric object."""
        if RANK == 0:
            gathered_image_metrics = [None] * dist.get_world_size()
            dist.gather_object(metric.image_metrics, gathered_image_metrics, dst=0)
            metric.clear_image_metrics()
            for image_metrics in gathered_image_metrics:
                if image_metrics:
                    metric.image_metrics.update(image_metrics)
        elif RANK > 0:
            dist.gather_object(metric.image_metrics, None, dst=0)
            metric.clear_image_metrics()

    def gather_stats(self) -> None:
        """Gather stats from all GPUs."""
        if RANK == 0:
            gathered_stats = [None] * dist.get_world_size()
            dist.gather_object(self.metrics.stats, gathered_stats, dst=0)
            merged_stats = {key: [] for key in self.metrics.stats}
            for stats_dict in gathered_stats:
                for key, value in stats_dict.items():
                    merged_stats.setdefault(key, []).extend(value)
            gathered_json = [None] * dist.get_world_size()
            dist.gather_object(
                (self.jdict, self.gdict if self.build_gdict else None, self.pred_counts), gathered_json, dst=0
            )
            self.jdict = [x for jdict, _, _ in gathered_json for x in jdict]
            self.pred_counts = [x for _, _, counts in gathered_json for x in counts]
            if self.build_gdict:
                for key in "images", "annotations":
                    self.gdict[key] = [x for _, gdict, _ in gathered_json for x in gdict[key]]
            self.metrics.stats = merged_stats
            self.seen = self.num_images
        elif RANK > 0:
            dist.gather_object(self.metrics.stats, None, dst=0)
            dist.gather_object((self.jdict, self.gdict if self.build_gdict else None, self.pred_counts), None, dst=0)
            self.jdict = []
            self.metrics.clear_stats()
        if RANK > -1:
            for _, _, metric in self.metrics._ap_metrics():
                self._gather_image_metrics(metric)
        if self.args.plots and RANK > -1:
            matrix = torch.as_tensor(self.confusion_matrix.matrix, device=self.device)
            dist.reduce(matrix, dst=0, op=dist.ReduceOp.SUM)
            if RANK == 0:
                self.confusion_matrix.matrix = matrix.cpu().numpy()

    def get_stats(self) -> dict[str, Any]:
        """Calculate and return metrics statistics.

        Returns:
            (dict[str, Any]): Dictionary containing metrics results.
        """
        self.metrics.process(save_dir=self.save_dir, plot=self.args.plots, on_plot=self.on_plot)
        stats = self.metrics.results_dict
        if self.args.save_json and self.args.task == "detect":
            stats.update({f"metrics/mAP_{x}(B)": 0.0 for x in ("small", "medium", "large")})
            if self.training:
                stats = self.eval_json(stats)
        self.metrics.clear_stats()
        attr_results = {}
        if self.has_attrs:
            attr_results = self._calculate_attribute_metrics()
            self._attr_results = attr_results
        stats = {**stats, **attr_results}
        det_results = self.metrics.results_dict
        map5095 = det_results.get("metrics/mAP50-95(B)", det_results.get("metrics/mAP50-95", 0.0))
        det_p = det_results.get("metrics/precision(B)", det_results.get("metrics/precision", 0.0))
        det_r = det_results.get("metrics/recall(B)", det_results.get("metrics/recall", 0.0))
        attr_map = attr_results.get("attr_mAP", 0.0)
        stats["fitness"] = 0.50 * map5095 + 0.15 * det_p + 0.10 * det_r + 0.25 * attr_map
        return stats

    def print_results(self) -> None:
        """Print training/validation set metrics per class."""
        pf = "%22s" + "%11i" * 2 + "%11.3g" * len(self.metrics.keys)  # print format
        LOGGER.info(pf % ("all", self.seen, self.metrics.nt_per_class.sum(), *self.metrics.mean_results()))
        if self.metrics.nt_per_class.sum() == 0:
            LOGGER.warning(f"no labels found in {self.args.task} set, cannot compute metrics without labels")

        # Print results per class
        if self.args.verbose and not self.training and self.nc > 1:
            for i, c in enumerate(self.metrics.ap_class_index):
                LOGGER.info(
                    pf
                    % (
                        self.names[c],
                        self.metrics.nt_per_image[c],
                        self.metrics.nt_per_class[c],
                        *self.metrics.class_result(i),
                    )
                )

        if self.has_attrs and hasattr(self, "_attr_results"):
            LOGGER.info("\n" + "=" * 80)
            LOGGER.info("Attribute Detection Metrics:")
            LOGGER.info("=" * 80)
            LOGGER.info(f"{'Attribute':<30} {'mAP':>10} {'Precision':>12} {'Recall':>12}")
            LOGGER.info("-" * 80)
            if "attr_mAP" in self._attr_results:
                LOGGER.info(
                    f"{'Overall Attributes':<30} {self._attr_results['attr_mAP']:>10.4f} "
                    f"{self._attr_results.get('attr_precision', 0):>12.4f} "
                    f"{self._attr_results.get('attr_recall', 0):>12.4f}"
                )
                LOGGER.info("-" * 80)
            for key, value in sorted(self._attr_results.items()):
                if key.startswith("attr_") and key.endswith("_AP") and key != "attr_mAP":
                    attr_name = key[5:-3]
                    LOGGER.info(f"{attr_name:<30} {value:>10.4f}")
            LOGGER.info("=" * 80)

    def _process_batch(self, preds: dict[str, torch.Tensor], batch: dict[str, Any]) -> dict[str, np.ndarray]:
        """Return correct prediction matrix.

        Args:
            preds (dict[str, torch.Tensor]): Dictionary containing prediction data with 'bboxes' and 'cls' keys.
            batch (dict[str, Any]): Batch dictionary containing ground truth data with 'bboxes' and 'cls' keys.

        Returns:
            (dict[str, np.ndarray]): Dictionary containing 'tp' key with correct prediction matrix of shape (N, 10) for
                10 IoU levels.
        """
        if batch["cls"].shape[0] == 0 or preds["cls"].shape[0] == 0:
            return {"tp": np.zeros((preds["cls"].shape[0], self.niou), dtype=bool)}
        iou = box_iou(batch["bboxes"], preds["bboxes"])
        return {"tp": self.match_predictions(preds["cls"], batch["cls"], iou).cpu().numpy()}

    def _update_attribute_metrics(self, preds: dict[str, torch.Tensor], batch: dict[str, Any]) -> None:
        """Update attribute metrics by matching predicted and GT attributes."""
        if "attributes" not in preds or "attributes" not in batch:
            return

        attr_cls_ids = torch.tensor(list(self.attr_dims.keys()), device=preds["cls"].device, dtype=torch.long)
        gt_mask = torch.isin(batch["cls"].long(), attr_cls_ids)
        if not gt_mask.any():
            return

        gt_bboxes = batch["bboxes"][gt_mask]
        gt_cls = batch["cls"][gt_mask]
        gt_attrs = batch["attributes"][gt_mask]

        pred_attr_indices = sorted(
            [idx for idx, (cid, _) in preds.get("attributes", {}).items() if cid in self.attr_dims]
        )
        if len(pred_attr_indices) == 0:
            return

        pred_bboxes = preds["bboxes"][pred_attr_indices]
        pred_cls = preds["cls"][pred_attr_indices]
        pred_conf = preds["conf"][pred_attr_indices] if "conf" in preds else None
        remap = {old_idx: new_i for new_i, old_idx in enumerate(pred_attr_indices)}
        pred_attrs = {
            remap[i]: (cls_id, attr_list)
            for i, (cls_id, attr_list) in preds["attributes"].items()
            if i in remap
        }

        iou = box_iou(gt_bboxes, pred_bboxes)
        matches = self.match_predictions(pred_cls, gt_cls, iou)
        matches = matches[:, 0] if matches.ndim == 2 else matches

        for pred_idx in range(pred_bboxes.shape[0]):
            is_tp = matches[pred_idx]
            is_fp = not is_tp

            if pred_idx not in pred_attrs:
                continue
            cls_id, pred_attr_list = pred_attrs[pred_idx]
            if cls_id not in self.attr_dims:
                continue

            if is_tp:
                gt_i = int(torch.argmax(iou[:, pred_idx]).item())
                gt_attr_values = gt_attrs[gt_i]
            else:
                gt_attr_values = None

            for attr_idx, pred_attr_scores in enumerate(pred_attr_list):
                if pred_attr_scores.numel() == 0:
                    continue
                attr_key = (cls_id, attr_idx)
                pred_class = torch.argmax(pred_attr_scores).item()
                pred_conf_val = torch.softmax(pred_attr_scores, dim=0)[pred_class].item()

                if is_fp or gt_attr_values is None:
                    self.attr_stats["fp"][attr_key] += 1
                    self.attr_stats["matches"][attr_key].append(0)
                    self.attr_stats["conf"][attr_key].append(pred_conf_val)
                    continue

                gt_class = int(gt_attr_values[attr_idx].item())
                if gt_class < 0:
                    continue

                if pred_class == gt_class:
                    self.attr_stats["tp"][attr_key] += 1
                    self.attr_stats["matches"][attr_key].append(1)
                else:
                    self.attr_stats["fp"][attr_key] += 1
                    self.attr_stats["matches"][attr_key].append(0)
                self.attr_stats["conf"][attr_key].append(pred_conf_val)

        for gt_idx in range(gt_bboxes.shape[0]):
            cls_id = int(gt_cls[gt_idx].item())
            if cls_id in self.attr_dims and gt_attrs is not None:
                gt_attr_values = gt_attrs[gt_idx]
                for attr_idx in range(len(self.attr_dims[cls_id])):
                    gt_class = int(gt_attr_values[attr_idx].item())
                    if gt_class >= 0:
                        attr_key = (cls_id, attr_idx)
                        self.attr_stats["total"][attr_key] += 1

    def _calculate_attribute_metrics(self) -> dict[str, float]:
        """Calculate attribute mAP, Precision, and Recall from accumulated statistics."""
        if not self.attr_stats["conf"]:
            if any(self.attr_stats["total"].values()):
                results = {
                    "attr_mAP": 0.0,
                    "attr_precision": 0.0,
                    "attr_recall": 0.0,
                }
                for attr_key, total_gt in self.attr_stats["total"].items():
                    if total_gt > 0:
                        cls_id, attr_idx = attr_key
                        if cls_id in self.attributes:
                            attr_names = list(self.attributes[cls_id].keys())
                            attr_name = attr_names[attr_idx] if attr_idx < len(attr_names) else f"attr_{attr_idx}"
                        else:
                            attr_name = f"cls{cls_id}_attr{attr_idx}"
                        results[f"attr_{attr_name}_AP"] = 0.0
                return results
            return {}

        attribute_aps = {}
        all_precisions = []
        all_recalls = []

        for attr_key in self.attr_stats["conf"].keys():
            cls_id, attr_idx = attr_key
            confs = np.array(self.attr_stats["conf"][attr_key])
            matches = np.array(self.attr_stats["matches"][attr_key])
            total_gt = self.attr_stats["total"][attr_key]
            if total_gt == 0:
                continue

            sorted_idx = np.argsort(-confs)
            matches = matches[sorted_idx]

            tp = matches.cumsum()
            fp = (1 - matches).cumsum()
            precision = tp / (tp + fp + 1e-16)
            recall = tp / (total_gt + 1e-16)

            ap = self._compute_ap(recall, precision)
            all_precisions.append(precision[-1] if precision.size else 0.0)
            all_recalls.append(recall[-1] if recall.size else 0.0)

            if cls_id in self.attributes:
                attr_names = list(self.attributes[cls_id].keys())
                attr_name = attr_names[attr_idx] if attr_idx < len(attr_names) else f"attr_{attr_idx}"
            else:
                attr_name = f"cls{cls_id}_attr{attr_idx}"
            attribute_aps[f"attr_{attr_name}_AP"] = ap

        results = {
            "attr_mAP": np.mean(list(attribute_aps.values())) if attribute_aps else 0.0,
            "attr_precision": np.mean(all_precisions) if all_precisions else 0.0,
            "attr_recall": np.mean(all_recalls) if all_recalls else 0.0,
        }
        results.update(attribute_aps)
        return results

    @staticmethod
    def _compute_ap(recall: np.ndarray, precision: np.ndarray) -> float:
        """Compute AP given precision and recall arrays."""
        mrec = np.concatenate(([0.0], recall, [1.0]))
        mpre = np.concatenate(([0.0], precision, [0.0]))
        for i in range(mpre.size - 1, 0, -1):
            mpre[i - 1] = max(mpre[i - 1], mpre[i])
        idx = np.where(mrec[1:] != mrec[:-1])[0]
        ap = np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1])
        return ap

    def build_dataset(self, img_path: str, mode: str = "val", batch: int | None = None) -> torch.utils.data.Dataset:
        """Build YOLO Dataset.

        Args:
            img_path (str): Path to the folder containing images.
            mode (str): `train` mode or `val` mode, users are able to customize different augmentations for each mode.
            batch (int, optional): Size of batches, this is for `rect`.

        Returns:
            (Dataset): YOLO dataset.
        """
        fraction = get_split_fraction(self.args.fraction, self.args.split or "val")
        return build_yolo_dataset(
            self.args, img_path, batch, self.data, mode=mode, stride=self.stride, fraction=fraction
        )

    def get_dataloader(self, dataset_path: str, batch_size: int) -> torch.utils.data.DataLoader:
        """Construct and return dataloader.

        Args:
            dataset_path (str): Path to the dataset.
            batch_size (int): Size of each batch.

        Returns:
            (torch.utils.data.DataLoader): DataLoader for validation.
        """
        dataset = self.build_dataset(dataset_path, batch=batch_size, mode="val")
        # standalone val of a model with fewer classes; single_cls already maps every label to class 0
        if self.names and len(self.names) < self.data["nc"] and not self.args.single_cls:
            LOGGER.warning(f"Skipping labels of classes the model (nc={len(self.names)}) cannot predict.")
            dataset.update_labels(list(range(len(self.names))))
        return build_dataloader(
            dataset,
            batch_size,
            self.args.workers,
            shuffle=False,
            rank=-1,
            pin_memory=self.training,
            device=self.device,
        )

    def plot_val_samples(self, batch: dict[str, Any], ni: int) -> None:
        """Plot validation image samples.

        Args:
            batch (dict[str, Any]): Batch containing images and annotations.
            ni (int): Batch index.
        """
        plot_images(
            labels=batch,
            paths=batch["im_file"],
            fname=self.save_dir / f"val_batch{ni}_labels.jpg",
            names=self.names,
            class_colors=self.data.get("colors"),
            on_plot=self.on_plot,
        )

    def plot_predictions(
        self, batch: dict[str, Any], preds: list[dict[str, torch.Tensor]], ni: int, max_det: int | None = None
    ) -> None:
        """Plot predicted bounding boxes (and attribute labels) on input images and save the result.

        Annotator-based rendering: the baseline tensor-batching path cannot cat the per-detection
        'attributes' dict, and attribute text needs per-box annotation anyway.

        Args:
            batch (dict[str, Any]): Batch containing images and annotations.
            preds (list[dict[str, torch.Tensor]]): List of predictions.
            ni (int): Batch index.
            max_det (int | None): Maximum number of detections to plot per image, defaults to `args.max_det`.
        """
        if not preds:
            return

        from ultralytics.utils.plotting import Annotator, colors

        max_det = max_det or self.args.max_det
        base_conf = self.args.conf if hasattr(self.args, "conf") else 0.25
        conf_thres = max(base_conf, 0.25)
        max_det = min(max_det, 300) if max_det is not None else 300

        ann_images = []
        for si, pred in enumerate(preds):
            if not pred or "bboxes" not in pred:
                continue

            img = (batch["img"][si].detach().cpu().permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            img = np.ascontiguousarray(img)
            h, w, _ = img.shape
            annotator = Annotator(
                img,
                line_width=max(2, int(min(h, w) / 400)),
                font_size=max(18, int(min(h, w) / 30)),
                example=str(self.names),
                pil=True,
            )

            num_det = min(len(pred["bboxes"]), max_det)
            for det_idx in range(num_det):
                if "conf" in pred and pred["conf"][det_idx] < conf_thres:
                    continue
                box = pred["bboxes"][det_idx].detach().cpu().numpy()
                cls_id = int(pred["cls"][det_idx].item()) if "cls" in pred else -1
                conf = float(pred["conf"][det_idx].item()) if "conf" in pred else 0.0
                cls_name = self.names[cls_id] if 0 <= cls_id < len(self.names) else str(cls_id)
                label = f"{cls_name} {conf:.2f}"
                annotator.box_label(box, label, color=colors(cls_id, True))

                attrs_text = ""
                if "attributes" in pred and det_idx in pred["attributes"]:
                    try:
                        cls_attr_id, attr_list = pred["attributes"][det_idx]
                        attr_dict = self.attributes.get(cls_attr_id, {}) if hasattr(self, "attributes") else {}
                        attr_names = list(attr_dict.keys())
                        attr_values = list(attr_dict.values())
                        parts = []
                        for ai, scores in enumerate(attr_list):
                            if scores.numel() == 0 or scores.ndim != 1:
                                continue  # 退化/非一维切片(如 val 模型装配差异产生的伪 logits)直接跳过
                            probs = torch.softmax(scores, dim=0)
                            pred_idx = int(torch.argmax(probs).item())
                            conf_attr = float(probs[pred_idx].item())
                            name = attr_names[ai] if ai < len(attr_names) else f"attr{ai}"
                            value = None
                            if ai < len(attr_values):
                                values_list = attr_values[ai]
                                if pred_idx < len(values_list):
                                    value = values_list[pred_idx]
                            if value is not None:
                                parts.append(f"{name}={value}({conf_attr:.2f})")
                            else:
                                parts.append(f"{name}={pred_idx}({conf_attr:.2f})")
                        if parts:
                            attrs_text = " | ".join(parts)
                    except Exception as e:  # 属性文本只是画图装饰, 任何异常都不应中断训练
                        LOGGER.debug(f"attr label render skipped: {e}")
                        attrs_text = ""
                if attrs_text:
                    x1, y1, x2, y2 = map(int, box)
                    annotator.text([x1, y2], attrs_text, anchor="bottom", box_color=colors(cls_id, True))

            ann_images.append(annotator.result())

        if ann_images:
            imgs_tensor = torch.from_numpy(np.stack(ann_images)).permute(0, 3, 1, 2)
            plot_images(
                images=imgs_tensor,
                labels={},
                paths=batch["im_file"],
                fname=self.save_dir / f"val_batch{ni}_pred.jpg",
                names=self.names,
                class_colors=self.data.get("colors"),
                on_plot=self.on_plot,
            )

    def save_one_txt(self, predn: dict[str, torch.Tensor], save_conf: bool, shape: tuple[int, int], file: Path) -> None:
        """Save YOLO detections to a txt file in normalized coordinates in a specific format.

        Args:
            predn (dict[str, torch.Tensor]): Dictionary containing predictions with keys 'bboxes', 'conf', and 'cls'.
            save_conf (bool): Whether to save confidence scores.
            shape (tuple[int, int]): Shape of the original image (height, width).
            file (Path): File path to save the detections.
        """
        from ultralytics.engine.results import Results

        Results(
            np.zeros((shape[0], shape[1]), dtype=np.uint8),
            path=None,
            names=self.names,
            boxes=torch.cat([predn["bboxes"], predn["conf"].unsqueeze(-1), predn["cls"].unsqueeze(-1)], dim=1),
        ).save_txt(file, save_conf=save_conf)

    def pred_to_json(self, predn: dict[str, torch.Tensor], pbatch: dict[str, Any]) -> None:
        """Serialize YOLO predictions to COCO json format.

        Args:
            predn (dict[str, torch.Tensor]): Predictions dictionary containing 'bboxes', 'conf', and 'cls' keys with
                bounding box coordinates, confidence scores, and class predictions.
            pbatch (dict[str, Any]): Batch dictionary containing 'imgsz', 'ori_shape', 'ratio_pad', and 'im_file'.

        Examples:
            >>> result = {
            ...     "image_id": 42,
            ...     "file_name": "42.jpg",
            ...     "category_id": 18,
            ...     "bbox": [258.15, 41.29, 348.26, 243.78],
            ...     "score": 0.236,
            ... }
        """
        self.jdict.extend(self._coco_predictions(predn, pbatch))

    def _coco_predictions(self, predn, pbatch):
        """Build the original-image detections used by JSON export and official COCO box matching."""
        path = Path(pbatch["im_file"])
        image_id = int(path.stem) if path.stem.isnumeric() else path.stem
        boxes = ops.xyxy2xywh(predn["bboxes"])
        boxes[:, :2] -= boxes[:, 2:] / 2  # preserve the exported coordinates used by the reference evaluator
        return [
            {
                "image_id": image_id,
                "file_name": path.name,
                "category_id": self.class_map[int(c)],
                "bbox": [round(x, 3) for x in b],
                "score": round(s, 5),
            }
            for b, s, c in zip(boxes.tolist(), predn["conf"].tolist(), predn["cls"].tolist())
        ]

    def _coco_stats(self, records, predn, batch):
        """Score official annotations in original pixels using the detections and score precision of COCO export."""
        image_id = int(Path(batch["im_file"]).stem)
        labels = self.coco_labels[image_id]
        conf = np.array([r["score"] for r in records])
        pred_cls = predn["cls"].cpu().numpy()
        target_cls = np.array([self.class_map.index(a["category_id"]) for a in labels], dtype=int)
        crowd = np.array([bool(a["iscrowd"]) for a in labels], dtype=bool)
        stat = {
            "image_id": image_id,
            "target_cls": target_cls[~crowd],
            "conf": conf,
            "pred_cls": pred_cls,
        }
        thresholds = np.linspace(0.5, 0.95, self.niou)
        order = np.argsort(-conf, kind="stable")
        outside = np.array([not 0 <= r["bbox"][2] * r["bbox"][3] <= 1e10 for r in records], dtype=bool)
        for _, key, _ in self.metrics._ap_metrics():
            ignore = crowd
            if key == "tp_p":
                ignore = crowd | np.array([a["num_keypoints"] == 0 for a in labels], dtype=bool)
                stat["target_cls_p"] = target_cls[~ignore]
            matches = np.full((len(records), self.niou), -1, dtype=np.int8)
            for c in np.unique(pred_cls):
                idx = order[pred_cls[order] == c][: 20 if key == "tp_p" else 100]
                gt = np.flatnonzero(target_cls == c)[::-1]  # the last target wins equal-overlap ties in COCO
                if gt.size:
                    anns = [labels[i] for i in gt]
                    if key == "tp":
                        g = np.array([a["bbox"] for a in anns], dtype=np.float64)
                        d = np.array([records[i]["bbox"] for i in idx], dtype=np.float64)
                        inter = _box_intersection(ops.ltwh2xyxy(g), ops.ltwh2xyxy(d))
                        iou = self._coco_iou(inter, g[:, 2:].prod(1), d[:, 2:].prod(1), crowd[gt])
                    else:
                        iou = self._coco_task_overlap(anns, predn, idx, crowd[gt])
                    matches[idx] = _match_iou(iou, thresholds, ignore[gt], crowd[gt])
                else:
                    matches[idx] = 0
            if outside.any():  # COCO ignores unmatched detections outside its all-area range
                matches[(matches == 0) & outside[:, None]] = -1
            stat[key] = matches
        return stat

    @staticmethod
    def _coco_iou(inter, gt_area, dt_area, crowd):
        """Normalize box or mask intersection by detection area for crowds and union for ordinary targets."""
        area = np.where(crowd[:, None], dt_area, dt_area + gt_area[:, None] - inter)
        return np.divide(inter, area, out=np.zeros_like(inter, dtype=np.float64), where=inter > 0)

    @property
    def _annotation_file(self):
        """Return the reference annotation file for this validation split and task."""
        name = "instances_val2017.json"
        if self.args.task == "pose":
            name = "person_keypoints_val2017.json"
        elif self.is_lvis:
            name = f"lvis_v1_{self.args.split}.json"
        return self.data["path"] / "annotations" / name

    def scale_preds(self, predn: dict[str, torch.Tensor], pbatch: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Scale predictions to the original image size."""
        return {
            **predn,
            "bboxes": ops.scale_boxes(
                pbatch["imgsz"],
                predn["bboxes"].clone(),
                pbatch["ori_shape"],
                ratio_pad=pbatch["ratio_pad"],
            ),
        }

    def eval_json(self, stats: dict[str, Any]) -> dict[str, Any]:
        """Evaluate YOLO output in JSON format and return performance statistics.

        Args:
            stats (dict[str, Any]): Current statistics dictionary.

        Returns:
            (dict[str, Any]): Updated statistics dictionary with COCO/LVIS evaluation results.
        """
        if self.gdict:
            predictions = iter(self.jdict)
            pred_json = [
                {**next(predictions), "image_id": image["id"]}
                for image, count in zip(self.gdict["images"], self.pred_counts)
                for _ in range(count)
            ]
        else:
            pred_json = self.jdict if self.training else self.save_dir / "predictions.json"
        suffix = [prefix for prefix, _, _ in self.metrics._ap_metrics()]
        iou_types = [{"Box": "bbox", "Mask": "segm", "Pose": "keypoints"}[name] for name in suffix]
        return self.coco_evaluate(stats, pred_json, self.gdict or self._annotation_file, iou_types, suffix)

    def coco_evaluate(
        self,
        stats: dict[str, Any],
        pred_json: str | Path | list,
        anno_json: str | Path | dict,
        iou_types: str | list[str] = "bbox",
        suffix: str | list[str] = "Box",
    ) -> dict[str, Any]:
        """Evaluate COCO/LVIS or custom COCO-format detection metrics using faster-coco-eval.

        Args:
            stats (dict[str, Any]): Dictionary to store computed metrics and statistics.
            pred_json (str | Path | list): Path or in-memory predictions in COCO format.
            anno_json (str | Path | dict): Path or in-memory ground truth in COCO format.
            iou_types (str | list[str]): IoU types to evaluate, such as "bbox", "segm", or "keypoints".
            suffix (str | list[str]): Metric suffixes corresponding to the IoU types.

        Returns:
            (dict[str, Any]): Updated stats dictionary containing the computed COCO-format evaluation metrics.
        """
        # single_cls predictions all carry one category, which COCO/LVIS annotations cannot score
        if len(self.jdict) and (self.gdict or ((self.is_coco or self.is_lvis) and not self.args.single_cls)):
            LOGGER.info("\nEvaluating faster-coco-eval mAP...")
            try:
                for x in pred_json, anno_json:
                    if isinstance(x, (str, Path)):
                        assert Path(x).is_file(), f"{x} file not found"
                iou_types = [iou_types] if isinstance(iou_types, str) else iou_types
                suffix = [suffix] if isinstance(suffix, str) else suffix
                check_requirements("faster-coco-eval>=1.6.7")
                from faster_coco_eval import COCO, COCOeval_faster

                anno = getattr(self, "_coco_api", None) or COCO(anno_json)
                self._coco_api = anno
                pred = anno.loadRes(pred_json)
                for i, iou_type in enumerate(iou_types):
                    val = COCOeval_faster(
                        anno, pred, iouType=iou_type, lvis_style=self.is_lvis, print_function=LOGGER.info
                    )
                    val.params.imgIds = (
                        anno.getImgIds()
                        if self.gdict
                        else [int(Path(x).stem) for x in self.dataloader.dataset.im_files]
                    )
                    if not self.gdict and self.args.classes is not None:
                        val.params.catIds = [self.class_map[c] for c in np.atleast_1d(self.args.classes)]
                    val.evaluate()
                    val.accumulate()
                    val.summarize()

                    if not self.training and (self.is_coco or self.is_lvis):
                        stats[f"metrics/mAP50({suffix[i][0]})"] = val.stats_as_dict["AP_50"]
                        stats[f"metrics/mAP50-95({suffix[i][0]})"] = val.stats_as_dict["AP_all"]
                        stats["fitness"] = 0.9 * val.stats_as_dict["AP_all"] + 0.1 * val.stats_as_dict["AP_50"]
                    for x in "small", "medium", "large":
                        if f"AP_{x}" in val.stats_as_dict:  # COCO keypoint evaluation has no small area range
                            key = f"metrics/mAP_{x}({suffix[i][0]})"
                            stats[key] = self.metrics.area_ap[key] = val.stats_as_dict[f"AP_{x}"]
                    if not self.training and self.is_lvis:
                        stats[f"metrics/APr({suffix[i][0]})"] = val.stats_as_dict["APr"]
                        stats[f"metrics/APc({suffix[i][0]})"] = val.stats_as_dict["APc"]
                        stats[f"metrics/APf({suffix[i][0]})"] = val.stats_as_dict["APf"]

                if self.is_lvis:
                    stats["fitness"] = stats["metrics/mAP50-95(B)"]  # always use box mAP50-95 for fitness
            except Exception as e:
                LOGGER.warning(f"faster-coco-eval unable to run: {e}")
        return stats
