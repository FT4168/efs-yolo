# EFS-YOLO: neck-level modifications for small-target fire and smoke detection

Reference implementation accompanying the manuscript

> Neck-level modifications and the small-target gap in early fire and smoke
> detection: a controlled study of EFS-YOLO on the D-Fire benchmark

## What this repository contains

EFS-YOLO is YOLOv11n with three changes confined to the neck:

| Component | Change | Where |
|---|---|---|
| P2 small-target head | adds a 160 x 160 prediction branch | `efs_yolo11n.yaml` |
| CBAM | channel + spatial attention at two neck positions | `efs_modules.py` |
| GSConv / VoVGSCSP | lightweight convolutions replacing standard ones | `efs_modules.py` |

On the D-Fire benchmark the configuration reaches 2.52 M parameters and
10.0 GFLOPs at 640 x 640, with 77.8% mAP@0.5 and 45.9% mAP@0.5:0.95 on the
validation split, against 78.2% and 46.5% for an unmodified YOLOv11n trained
under the same protocol. **The modifications do not improve accuracy.** The
manuscript reports this as a negative result and analyses it by object size;
the stratified analysis is the contribution, not the architecture.

## Environment

Tested with Python 3.13, PyTorch 2.11 + CUDA 13.0 and ultralytics 8.4.226.
The patch in `patch_ultralytics.py` edits the source of that specific
ultralytics version and will fail on other versions. Pin it:

```bash
pip install -r requirements.txt
```

## Quick start

```bash
# 1. register the custom modules inside ultralytics (run once per environment)
python patch_ultralytics.py

# 2. train the baseline
python train.py --model yolo11n.pt --data /path/to/data.yaml --name v11n

# 3. train EFS-YOLO
python train.py --model efs_yolo11n.yaml --data /path/to/data.yaml --name efs
```

`train.py` applies the patch automatically when the model argument is a
`.yaml` file, so step 1 is only needed if you want to verify the modules build
before starting a run.

## Dataset

D-Fire: 21,527 images and 26,557 bounding boxes over two classes, fire and
smoke, of which 9,838 images carry no annotation and act as background.
Publicly available from

* https://github.com/gaia-solutions-on-demand/DFireDataset
* https://www.kaggle.com/datasets/sayedgamal99/smoke-fire-detection-yolo

Download is not automated: the dataset is several gigabytes and is not
redistributed here. `data.yaml.example` documents the layout the scripts expect
(`images/` and `labels/` directories per split, YOLO normalised `txt` labels).

Object sizes in the test split, following the COCO convention of absolute
bounding-box area: 1,023 instances below 32 x 32 px, 1,845 between 32 x 32 and
96 x 96, and 2,325 at or above 96 x 96.

## Evaluation

The stratified metric is not produced by the ultralytics validator, so it is
implemented here:

```bash
python eval_size.py --weights runs/efs/weights/best.pt --data data.yaml --split test
```

```text
AP@0.5 by object size: {'small': 17.6, 'medium': 56.2, 'large': 77.5, 'all': 76.8}
instances per stratum : {'small': 1023, 'medium': 1845, 'large': 2325}
AP@0.5 by class id    : {0: 82.5, 1: 71.1}
```

Before using it, calibrate it against the official validator on the validation
split. On D-Fire the script reproduces the official mAP@0.5 within 0.7 points
(77.2 against 77.9 for EFS-YOLO), which is the check that licenses its use on
the strata the validator cannot report.

Two implementation notes, both learned the hard way:

1. Detections are accumulated per `(stratum, class)` pair, and overall AP is
   accumulated separately in a single pass. Adding the three strata together to
   obtain the overall figure triple-counts every false positive and depresses
   AP by roughly fifteen points.
2. A detection that matches nothing is a false positive in all three strata,
   following the COCO area rule; a detection that matches an instance in one
   stratum is ignored by the other two.

## Files

| File | Purpose |
|---|---|
| `efs_modules.py` | CBAM, GSConv, GSConvBlock, VoVGSCSP and `register()` |
| `efs_yolo11n.yaml` | model definition, 32 layers, four detection heads |
| `patch_ultralytics.py` | adds the custom modules to `parse_model` |
| `train.py` | training entry point for both models |
| `eval_size.py` | AP@0.5 stratified by object area |
| `data.yaml.example` | dataset layout expected by the scripts |
| `requirements.txt` | pinned dependencies |

## License

MIT, see `LICENSE`.

## Contact

Lei Lei (corresponding author), School of Fire Prevention Engineering,
China People's Police University.
