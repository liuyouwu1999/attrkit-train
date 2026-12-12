<div align="center">

<img src=".github/assets/logo.png" width="140" alt="attrkit logo"/>

# attrkit-train — attr-YOLO

**Per-instance attributes on YOLO detection boxes**

[![License: AGPL v3](https://img.shields.io/badge/License-AGPL%20v3-blue.svg)](LICENSE)
![Based on](https://img.shields.io/badge/based%20on-Ultralytics%208.4.225-0B5CB5)

[简体中文](README.md) | English

> Not affiliated with or endorsed by Ultralytics. YOLO is a trademark of Ultralytics.
> This project extends Ultralytics (AGPL-3.0) without affiliation or endorsement.

An `ultralytics==8.4.225` extension: every detected box carries per-instance attributes
(e.g. `type: bus/car/truck`).

[Install](#install-three-steps) · [Training](#how-training-works) · [Why attributes](#why-attributes-instead-of-splitting-classes) · [Support matrix](#support-matrix) · [Demo](#demo-coco-2017-vehicle-subset-reproducible) · [Ecosystem](#ecosystem)

</div>

## Ecosystem

- [attrkit-label](https://github.com/liuyouwu1999/attrkit-label): generic attribute annotation tool (GPL-3.0)
- [attrkit-infer](https://github.com/liuyouwu1999/attrkit-infer): C++ inference engine (MIT), decodes per this repo's export format

## Why attributes instead of splitting classes?

To tell whether a person wears a helmet or whether a car is a truck, the common approaches
are: a detection model plus cascaded classifiers for the state, or encoding the state into
classes, treating `person_no_helmet` as one class. In attrkit, the state does not occupy the
class table: "person" remains one class, and helmet on/off, reflective vest on/off and
dangerous item carried are output as attributes together with each detection box. Five
benefits:

1. With states as classes, the class count grows with attribute combinations; with attributes,
   a new state only needs one more set of attribute labels, and the class table stays
   unchanged.
2. A person on the phone differs little in appearance from one who isn't. As separate classes,
   the detector tends to output two heavily overlapping boxes with different classes on the
   same person, and both boxes can survive. With attributes, the options within one attribute
   are mutually exclusive — decoding picks exactly one value per attribute, so a box never
   carries both "on the phone" and "not on the phone", and the number of boxes is decided by
   the detection head alone.
3. Deployment uses a single model: one forward pass outputs boxes and attributes together,
   without cascaded classifiers. Memory usage and latency are lower, which suits edge devices.
4. Adding an attribute means adding one set of labels and fine-tuning the attribute head; the
   detector backbone is not retrained.
5. Validation reports per-attribute AP. In the cascade approach, the state is judged by a
   classifier whose metrics are separate from the detection metrics, so a failing state means
   checking several models. With states as classes, a single class AP mixes localization error
   with state error, and the state's own accuracy cannot be separated out. Attributes are
   evaluated per group, so a weak attribute value can be found directly and targeted with more
   data.

```
data.yaml (attributes) ──▶ python install_attr.py ──▶ YOLO train (detect + attr head)
                                                    ──▶ val (per-attribute metrics)
                                                    ──▶ export ONNX + attribute INI
```

## Install (three steps)

```bash
pip install ultralytics==8.4.225
python install_attr.py                # version gate + anchor patches + overlay + smoke test
yolo detect train data=<your data.yaml> model=cfg/models/26/yolo26-attr-n.yaml imgsz=416
```

- `install_attr.py` supports **ultralytics==8.4.225** (tested version); for an installed env run
  `--uninstall` first
- Any failure rolls back automatically (originals restored, copied files removed)
- Uninstall: `python install_attr.py --uninstall`
- AGPL note: this repo redistributes modified Ultralytics files (AGPL-3.0 §5(a) annotated
  per file); serving the model over a network requires offering source per AGPL §13

### Quick start (bundled example data)

No attribute data at hand yet? Run the basic training first (CPU works):

```bash
python tools/make_example_dataset.py --out datasets/example-vehicle
yolo detect train data=datasets/example-vehicle/data.yaml \
    model=cfg/models/26/yolo26-attr-n.yaml imgsz=416 epochs=20 batch=8
```

The script generates synthetic vehicle images with `type: bus/car/truck` attribute labels
and a ready-made data.yaml; the training log ends with per-attribute metrics
(Attribute Detection Metrics).

## How training works

### Architecture and data flow

![architecture](docs/architecture_en.png)

*Training and deployment at a glance: (a) the dual-branch head with paired detection/attribute outputs; (b) attribute-aware joint optimization (dedicated TAL assignment + per-value focal, undamped weight); (c) deployment — ONNX export, INI-driven C++ decoding, JSON output.*

Two output tensors (export details in [docs/export-format.md](docs/export-format.md)):

| tensor | shape | meaning |
|---|---|---|
| `output0` | `[1,300,6]` | end2end detection rows: x1, y1, x2, y2, conf, cls |
| `attr_topk` | `[1,300,Dc]` | per-row attribute logits, Dc = total attribute values, concatenated in data-yaml declaration order |

Inside the detection head:

![head](docs/head_architecture.svg)

*DetectWithAttributes head — P3/P4/P5 are the PAN-fused outputs, no further channel fusion inside the head.
The two branches share the same structure with independent weights — the official
cv2 (box) / cv3 (cls) columns are untouched, and a new attribute branch cv4 is added, three Conv 3×3 layers
followed by a 1×1 output of Dc channels, producing per-anchor attribute logits (c4 = max(C3/2, 2·Dc, 32)).
The one2one branch's cv4 is an independent copy with gradients not detached; end-to-end decoding takes the
Top-300 rows by class score and gathers attribute logits with the same index, yielding `attr_topk`
row-aligned with output0. With `attr_mode=roi`, cv4 is replaced by RoIAlign 7×7 + two conv layers + an FC
head that reads every box at the same resolution (optional).*

### Attribute loss

- Per-value focal classification on the TAL-assigned positive anchors
  (`attr_gamma=2.0`, `attr_alpha=0.25`)
- Total loss = detection loss (box + cls + dfl) + `attr` weight (default `0.5`) × attribute loss
- Attribute gradients flow into the backbone (`attr_one2one_detach=False` default): the
  attribute task participates in feature learning, with no cost to detection
  (mAP50 0.649 vs 0.648 in the ablation)
- The attribute branch uses its own assigner (`attr_assign=[10,3]` default: the 3 best
  anchors per GT receive attribute supervision instead of reusing the detection one2one
  assignment) and its term is never damped (`attr_no_decay=True` default, instead of the
  one2many 0.8→0.1 schedule) — dropping these fixes and returning to the original setup
  drops type accuracy from 90.0% to 87.8%
- A RoI attribute head is also available (`attr_mode=roi`): each box is pooled to a 7×7
  feature map before classification, matching the crop-classifier supervision density;
  the default dense per-anchor mode is stronger on this demo
- `attr_cb_beta` and `attr_logit_adj_tau` are available for imbalanced attribute values

### Segmentation attribute head and two-phase attribute training

The `spike/attr-seg` branch adds an instance-segmentation attribute head, `SegmentWithAttributes`: a set of attribute branches runs beside the yolo26-seg mask head (`attr_mode=roi` for single-level, or `attr_roi_level=-1` for a P3/P4/P5 tower), and the export produces four outputs (output0 / attr_topk / mask_coeff / proto): the first two share the detection format, while mask_coeff and proto follow the native yolo26-seg layout.

For segmentation we recommend two-phase attribute training; `tools/attr_train.py` runs the whole thing in one command (imgsz applies to both phases — pass `imgsz=416`, default 416):

```bash
python tools/attr_train.py task=segment model=cfg/models/26/yolo26-attr-seg-n.yaml \
    data=<your data.yaml> imgsz=416 epochs=200 batch=32
```

1. **Main training**: the mask, detection and dense attribute heads train jointly as usual;
2. **Offline attribute-head retraining** (runs automatically): with the trunk frozen, features are cropped at each GT box with each side expanded by 10%, and the attribute head is retrained as a standalone classifier with class-balanced cross-entropy, then its weights are written back into the model, producing `<best>_attr.pt` (ready for `yolo export`).

Why two phases: the mask, semantic-segmentation and attribute tasks share the same features, and late in joint training the gradient pressure from the other tasks washes out the rare-value solution the attribute head has learned. Two-phase training retrains the attribute head only — the trunk and the detection/mask heads keep their weights, and detection and mask metrics stay identical to joint training.

On a vehicle dataset built from a COCO vehicle subset, reusing COCO classes as type labels with segmentation polygons (15000 train / 707 val, not shipped with the repository), under the same evaluation protocol (attribute top-1 accuracy: predictions and GT matched per class at IoU≥0.5, then judged per instance; both variants share the same detection trunk and the same 1312-instance match set):

| Variant | Overall | bus | car | truck |
|---|---|---|---|---|
| dense joint | 77.4% | 39.8% | **99.0%** | 28.0% |
| two-phase | **84.5%** | **78.5%** | 92.9% | **58.2%** |

The 99.0%→92.9% on car is the intended trade-off of class-balanced weighting: it deliberately tilts accuracy toward the rare values (bus/truck) at the cost of a small regression on the common one.

Numbers and the evaluation protocol are archived in [assets/attrseg/comparison_metrics.md](assets/attrseg/comparison_metrics.md). The detection head has no mask/semantic competition, and dense joint training remains the best option there (89.3% vs 87.7% for two-phase, on a separate detection-annotated dataset), so detection keeps its default.

To retrain only the attribute head of an existing model:

```bash
python tools/attr_stage2.py --weights runs/xxx/weights/best.pt \
    --data <your data.yaml> --roi-level -1 --export-onnx
```

### Metrics

`yolo detect val` reports per-attribute AP / Recall next to the detection metrics; the
per-value breakdown shows which value is weak. The validation fitness is extended to
`0.50·mAP50-95 + 0.15·P + 0.10·R + 0.25·attr_mAP`, and best.pt is selected by it
(see `docs/modifications.md`).

## Support matrix

| ultralytics | status |
|---|---|
| 8.4.225 | ✅ tested |
| other 8.4.x | ⚠️ anchors are version-pinned; untested |

Known limitation: `yolo predict` results do not carry attribute fields yet; attribute
consumption goes through the exported ONNX + INI path (see
[attrkit-infer](https://github.com/liuyouwu1999/attrkit-infer)).

## Demo (COCO 2017 vehicle subset, reproducible)

car/bus/truck are merged into `vehicle`, and the original class names become the per-instance
attribute `type: bus/car/truck` — attribute labels come directly from the COCO class
annotations, zero manual attribute labeling, crowd boxes removed (CC BY 4.0).

The COCO demo has a single attribute — the setting where this scheme's advantage is smallest,
so read its numbers as a conservative lower bound: attribute modeling costs near nothing as
attributes grow (fixed class table, the attribute head just widens its 1×1 output layer to Dc),
the two-stage pipeline adds a classifier head and a forward pass per attribute, and class-split
explodes combinatorially (3 attributes × 3 values = 27 subclasses). The designed advantage is on
multi-class, multi-attribute custom data.

- Data: train2017 vehicle-image subset, 15,000 images / 57,471 boxes (rare classes kept in
  full, car-only images sampled); val2017 vehicle images, 707 images / 2,615 boxes for
  validation
- Training: `yolo26-attr-n @ 416, 200 epochs, batch 32` (single GPU, 156 min); the merged
  single-class detector, class-split detector and classifier in the comparison used the
  same data and epochs

How each metric below is computed and what it means:

| metric | computation / meaning |
|---|---|
| detection mAP50 / mAP50-95 | standard COCO detection AP, boxes only (no attributes); 50 = IoU threshold fixed at 0.5, 50-95 = averaged over 0.5–0.95 |
| Precision / Recall | box-level precision / recall from `yolo val` |
| type accuracy | of the boxes matched to a GT, the share whose predicted attribute equals the GT type — the box must match first, then the type on it is checked |
| per-value F1 | harmonic mean of precision and recall, computed separately for bus / car / truck |
| joint recall / precision | the numerator counts predictions whose box matches a GT AND whose type is correct; denominators are all GT (2,615) / all predictions — localization and attributes scored together |
| same-subject duplicates | predictions that match no GT yet overlap some GT with IoU ≥ 0.5 — the same subject reported more than once |
| params / ONNX size / GPU·CPU latency | model footprint and inference cost; the latency measurement protocol is described below the table |

| metric | value |
|---|---|
| detection mAP50 / mAP50-95 (`yolo val`, 0–1) | 0.649 / 0.422 |
| Precision / Recall (0–1) | 0.802 / 0.540 |
| type attribute accuracy (%, matched pairs, exported ONNX) | 90.0 |
| per-value F1 bus / car / truck (0–1) | 0.715 / 0.610 / 0.436 |

### Three-way comparison under one protocol

conf 0.25, IoU>=0.5 matching, same 707-image val; recall / precision / duplicates take the
NMS-free one2one path (the exported-ONNX deployment setup). Joint metric: a detection only
counts when its box matches AND its predicted type is right. The two-stage scheme is a
standalone pipeline: the merged single-class detector outputs boxes, each box is cropped and
sent to a classifier, and the type is attached to the box before scoring. Best value per
column in bold.

| scheme | detection mAP50 (0–1) | joint recall (%) | joint precision (%) | type accuracy (%) | same-subject duplicates (count) | params (M) | ONNX weights (MB) | GPU latency (ms) | CPU latency (ms) |
|---|---|---|---|---|---|---|---|---|---|
| class-split (3-class detector) | 0.590 | 44.1 | 74.0 | **90.4** | 135 | **2.5M** | **9.7MB** | **9.0ms** | 13.3ms |
| detector + classifier (two-stage) | **0.649** | **45.8** | 72.6 | 89.5 | 117 | 4.04M | 15.9MB | 12.3ms | 24.1ms |
| attribute model | **0.649** | 44.4 | **76.5** | 90.0 | **80** | 2.87M | 10.5MB | 9.6ms | **12.6ms** |

Metric protocol: mAP50 is each model's final-epoch validation run; GPU latency is measured on
an NVIDIA GPU with the PyTorch .pt model, CPU latency with the ONNX Runtime deployment decode —
both at batch size 1, 5-image warmup, then mean per-image latency over 40 images × 3 runs
(ms/image).

Reading the results: class-splitting damages detection itself (mAP50 about 6 points lower)
and keeps the most duplicates; the two-stage scheme recalls the most because the dedicated
classifier receives cleaner crops, but it runs two forwards, carries the largest
weights/parameter count and is the slowest; the attribute model keeps detection intact, has
the highest prediction accuracy (joint box+type metric), about 60% of the duplicates of
class-split, the lowest CPU latency and a single model in a single forward pass, with type
accuracy on par with class-split (90.0% vs 90.4%).

Joint recall decomposes into box recall × type accuracy (49.3% × 90.0% ≈ 44.4%). The
attribute model's box recall ranks second (49.3%, above class-split's 48.7%). On the same
1,127 GT matched by all three schemes the type accuracies are attribute 91.7%, class-split
91.0%, two-stage 90.7% — the attribute model leads, showing that after the supervision fix
(see the loss section above for the supervision ablation) an attribute branch on a shared
backbone is no weaker at type discrimination than a dedicated classifier
(see `assets/demo/comparison_metrics.md`).

Note that type accuracy's denominator is each scheme's own matched set: the more
aggressively a scheme recalls, the more hard samples enter the denominator and the lower
the metric is pushed, so comparing it across schemes exaggerates the gap. Compare on the
common-set basis (the 1,127 GT above) and on joint recall, whose denominator is always all
GT; type accuracy is for within-scheme diagnosis only.

### Duplicate boxes vs confidence

`yolo predict` defaults to one2many + NMS (NMS IoU 0.45); an exported ONNX takes one2one
with no NMS. Each model was trained once for 200 epochs. Predictions are greedily matched to
GT in confidence order (IoU>0.5); a detection counts only when the box matches and the type
is right (joint metric); an unmatched prediction overlapping any GT with IoU>=0.5 counts as
a duplicate. Numbers come from `tools/eval_duplicates.py`, which self-checks the manual
attribute NMS path against `predict()` (50 images), the .pt forward against the exported
ONNX (20 images) and offline threshold filtering against direct inference (40 images per
path).

#### one2many + NMS (`yolo predict` default path)

Recall / precision (%, joint metric; best recall and best precision per column in bold):

| scheme | R/P @ 0.25 | R/P @ 0.30 | R/P @ 0.35 | R/P @ 0.40 | R/P @ 0.45 | R/P @ 0.50 |
|---|---|---|---|---|---|---|
| class-split | 44.2 / 79.5 | 41.4 / 81.7 | 38.5 / 84.0 | 36.4 / **86.6** | 33.6 / **89.1** | 30.6 / **89.8** |
| detector + classifier (two-stage) | **45.7** / 78.5 | **43.6** / 82.2 | **41.2** / 83.6 | **38.0** / 84.9 | **35.5** / 86.0 | **33.0** / 86.6 |
| attribute model | 42.8 / **81.8** | 40.5 / **83.9** | 38.2 / **86.0** | 35.8 / 86.4 | 33.4 / 87.0 | 30.5 / 87.5 |

Same-subject duplicate boxes (count; whole val, best per column in bold; in parentheses the
cross-class ones — the predicted type differs from the covered GT):

| scheme | 0.25 | 0.30 | 0.35 | 0.40 | 0.45 | 0.50 |
|---|---|---|---|---|---|---|
| class-split | 44 (28) | 38 (25) | 29 (19) | 20 (12) | 10 (6) | 6 (4) |
| detector + classifier (two-stage) | 4 | 1 | **0** | **0** | **0** | **0** |
| attribute model | **1** (1) | **0** | **0** | **0** | **0** | **0** |

#### one2one no NMS (the exported-ONNX deployment path)

| scheme | R/P @ 0.25 | R/P @ 0.30 | R/P @ 0.35 | R/P @ 0.40 | R/P @ 0.45 | R/P @ 0.50 |
|---|---|---|---|---|---|---|
| class-split | 44.1 / 74.0 | 41.4 / 78.7 | 39.1 / 81.4 | 36.6 / **84.4** | 34.1 / **87.4** | 31.5 / **89.4** |
| detector + classifier (two-stage) | **45.8** / 72.6 | **43.3** / 77.0 | **40.5** / 79.6 | **38.7** / 82.1 | **36.5** / 83.4 | **34.0** / 84.0 |
| attribute model | 44.4 / **76.5** | 42.4 / **80.1** | **40.5** / **82.3** | 38.3 / 84.2 | 36.3 / 85.4 | 33.6 / 86.3 |

Same-subject duplicate boxes (count; whole val, best per column in bold; parentheses = cross-class ones):

| scheme | 0.25 | 0.30 | 0.35 | 0.40 | 0.45 | 0.50 |
|---|---|---|---|---|---|---|
| class-split | 135 (33) | 85 (20) | 58 (10) | 36 (6) | 17 (2) | 8 |
| detector + classifier (two-stage) | 117 (6) | 70 (2) | 48 | 31 | 23 | 15 |
| attribute model | **80** (5) | **44** (3) | **32** (1) | **22** (1) | **13** | **5** |

Reading: with one2many + NMS, the duplicates class-split keeps are mostly cross-class (the
same subject reported as both bus and truck); class-wise NMS cannot suppress them and raising
the confidence does not remove them all, while both single-class schemes drop to 0 from conf
0.35. On one2one the attribute model keeps the fewest duplicates at every confidence, and all
three shrink to single digits at 0.50. The recall/precision pattern is the same on both
paths: the two-stage pipeline recalls the most, while the attribute model is the most precise
up to conf 0.35 with class-split taking over on the high-confidence end (fewer, more precise
boxes survive); the attribute model gives up about 1.4 recall points versus two-stage in
exchange for a single model, a single forward pass, the fewest duplicates and the fastest
CPU decode.

Inference result ([attrkit-infer](https://github.com/liuyouwu1999/attrkit-infer) on the exported ONNX, real run):

![predicted](assets/demo/predicted.jpg)

### Reproducing the evaluation (data and weights)

Every table above can be re-run at any time: the val set and all weights ship as
[Release v0.1.0](https://github.com/liuyouwu1999/attrkit-train/releases/tag/v0.1.0) assets.

| asset | contents |
|---|---|
| `vehicle_attr_val.zip` | 707-image val set (`images/val` + `labels/val` + `data.yaml`; COCO val2017 vehicle subset, CC BY 4.0) |
| `best-attr.pt` / `best-attr.onnx` / `attr.ini` / `labels.txt` | attribute model weights / exported ONNX / attribute INI / class table |
| `best-det-merged.pt` / `best-det-split3.pt` / `best-cls-crop.pt` | merged single-class detector / class-split detector / crop classifier used in the comparison |
| `sample.jpg` / `py_ref.json` | parity sample image and Python reference (for attrkit-infer's `tools/parity_check.py`) |

After downloading, run this in a patched ultralytics==8.4.225 environment
(`eval_duplicates.py` produces the two confidence tables above, `eval_latency.py` the
latency and weight sizes):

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

The training set (train2017 vehicle subset, 15,000 images) is too big to bundle; download
COCO from the official source and convert it with `tools/convert_coco.py`, then train with
the parameters above. Full comparison data lives in `assets/demo/comparison_metrics.md` and
`assets/demo/duplicates.json`.

Repro commands and the converter live in `tools/`; demo assets (ONNX/INI/sample/parity
reference) in `assets/demo/`, full comparison data in `assets/demo/comparison_metrics.md`.

## Declaring attributes (data yaml)

```yaml
nc: 1
names: {0: vehicle}
attributes:
  0:
    type: [bus, car, truck]
```

Multiple attribute groups on one class are concatenated in declaration order,
e.g. a person wearing a helmet while on the phone (full template:
`examples/person-attr.yaml`):

```yaml
nc: 1
names: {0: person}
attributes:
  0:
    helmet: ['no', 'yes']
    phone: ['not_calling', 'calling']
```

Single-group template: `examples/vehicle-attr.yaml`.

## Model output layout

The exported ONNX contains `output0 [1,300,6]` (end2end detection rows: x1,y1,x2,y2,conf,cls)
and `attr_topk [1,300,Dc]` (Dc = total attribute value count, 3 in the demo; per-detection
logits concatenated in data-yaml attribute order) —
full details in [docs/export-format.md](docs/export-format.md); the inference side
[attrkit-infer](https://github.com/liuyouwu1999/attrkit-infer) decodes with the INI plus this format.

## Tools

- `tools/make_example_dataset.py` — generate the synthetic example dataset (quick start)
- `tools/convert_coco.py` — COCO 2017 → attribute label format (demo reproduction)
- `tools/eval_duplicates.py` — duplicates and joint recall/precision for three schemes on two inference paths, scanned over confidence (demo tables)
- `tools/eval_latency.py` — params, ONNX weight sizes and GPU/CPU latency for the three schemes
- `tools/export_attr.py` — export ONNX with attribute outputs
- `tools/gen_attr_ini.py` — generate the attribute INI from data.yaml
- `tools/strip_metadata.py` — strip non-inference metadata (timestamps, framework version) from exported ONNX
- `tools/attr_stage2.py` — retrain the attribute head offline on a trained model and transplant it (phase 2 of two-phase attribute training)
- `tools/attr_train.py` — main training + automatic offline attribute-head training + export, one command (recommended entry for segmentation attributes)

## License

AGPL-3.0 — see [LICENSE](LICENSE). Per-file list of redistributed modified Ultralytics files: [docs/modifications.md](docs/modifications.md) (§5(a)).
