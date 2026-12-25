# AKUDENTAL-WBF

Code, predictions, trained weights and results for the article

> M. Yurdakul, D. Ulusoy, M. Tassoker. *A weighted boxes fusion ensemble of YOLO detectors for tooth numbering and restoration detection on panoramic radiographs.* Manuscript under review, 2026.

The study compares 41 pretrained detectors on the official five folds of the [AKUDENTAL](https://github.com/melihoz/AKUDENTAL) dataset (333 panoramic radiographs, 35 classes: 32 teeth and 3 types of restoration). The five detectors with the best validation scores are combined with weighted boxes fusion (WBF). The ensemble is also tested on [DENTEX](https://doi.org/10.48550/arXiv.2305.19112) without retraining.

![Workflow of the ensemble](docs/workflow.png)

## Results

Test folds of AKUDENTAL, mean ± SD of five folds:

| Method | mAP50–95 | mAP50 | mAP75 | F1 |
|---|---|---|---|---|
| YOLO26x (best single detector) | 0.701 ± 0.016 | 0.955 | 0.849 | 0.926 |
| NMS, top 5 | 0.705 ± 0.013 | 0.954 | 0.859 | 0.900 |
| Soft-NMS, top 5 | 0.719 ± 0.015 | 0.960 | 0.868 | 0.932 |
| WBF, five YOLO26x with different seeds | 0.732 ± 0.014 | 0.967 | 0.887 | 0.938 |
| **WBF, top 5 (proposed)** | **0.733 ± 0.012** | **0.969** | **0.885** | **0.938** |
| WBF, top 30 | 0.743 ± 0.011 | 0.969 | 0.901 | 0.931 |

The proposed ensemble consists of YOLO26x, YOLOv8l, YOLO26l, YOLO11x and YOLO11l, with an IoU threshold of 0.75. Its improvement over YOLO26x in mAP50–95 is 0.032 (95% CI 0.027 to 0.035). On DENTEX (634 radiographs), mAP50 increases from 0.787 to 0.821.

![Effect of the number of detectors](docs/ensemble_size.png)

## Contents

| Path | Content |
|---|---|
| `reproduce.py` | Recomputes the main tables from the stored predictions; no GPU needed |
| `predict.py` | Applies the ensemble to new images |
| `analysis/` | Fusion rules (`fusion.py`), COCO average precision (`cocolib.py`), statistics and charting outcomes (`revstats.py`), choice of the fusion settings (`select_fusion.py`), external test (`dentex_prepare.py`, `dentex_eval.py`), inference and timing |
| `training/` | Data preparation, training queue and training script; official folds (`split_manifest.json`) and validation ranking (`val_ranking.json`); additional seeds and input sizes in `extra_runs/` |
| `configs/` | Complete Ultralytics training arguments of the five ensemble members in each fold |
| `predictions/` | Predictions of all detectors for the validation and test images of each fold |
| `radiologist_labels/` | Labels of two radiologists for 30 test images and their answers for 99 reviewed boxes |
| `results/` | Result files behind the tables and figures, including Supplementary Data 1 |

Files that are too large for the repository are attached to the [release](https://github.com/ymyurdakul/AKUDENTAL-WBF/releases/tag/v1.0):

| File | Content | Size |
|---|---|---|
| `weights_fold0.zip` to `weights_fold4.zip` | Trained weights of the five ensemble members | 425 MB each |
| `predictions_dentex.zip` | Predictions of the five members on DENTEX | 40 MB |
| `SHA256SUMS.txt` | Checksums | |

## Reproducing the results

Python 3.10 or later on Linux or macOS. The dataset is needed for the reference labels.

```bash
git clone https://github.com/ymyurdakul/AKUDENTAL-WBF
cd AKUDENTAL-WBF
git clone https://github.com/melihoz/AKUDENTAL training/repo
pip install -r requirements.txt

python reproduce.py                    # ensembles and control configurations
python reproduce.py --detectors        # the 41 single detectors
python reproduce.py --bootstrap 1000   # confidence interval of the improvement
```

The first command takes less than a minute on eight CPU cores and prints the recomputed values next to those of the article. The study used commit `92e2cc3` of the AKUDENTAL repository; if its labels change later, run `git -C training/repo checkout 92e2cc3ae5eebc9de509311a3edefb7106fca7dd`.

The search over fusion rules, thresholds and numbers of detectors on the validation folds is repeated with `python analysis/select_fusion.py 8` (8 = number of processes).

### External test

1. Download the DENTEX training data and extract them so that `work/dentex/training_data/quadrant_enumeration/` exists.
2. Extract `predictions_dentex.zip` into `predictions/`.
3. Run:

```bash
pip install pillow pyyaml
python analysis/dentex_prepare.py
python analysis/dentex_eval.py 1000
```

## Using the ensemble on new images

```bash
pip install -r requirements-training.txt
# download weights_fold0.zip from the release, then
unzip weights_fold0.zip -d weights
python predict.py radiograph.png --weights weights/fold0 --save out
```

One line is printed per object: image, class, confidence and box corners in pixels. The weights and the program are for research and are not a medical device.

## Training

An NVIDIA GPU is needed; 24 GB of memory were used in the study.

```bash
pip install -r requirements-training.txt
python training/prepare_data.py        # folds in YOLO format
python training/download_weights.py    # pretrained weights
python training/worker.py 0            # trains the 205 jobs (41 detectors x 5 folds) on GPU 0
```

Several workers can run at the same time on different GPUs. All detectors use the same settings: 960 px, batch 4, AdamW, learning rate 0.001, up to 150 epochs with a patience of 30, seed 42, no flipping and no mosaic. Repeated training does not give bit-identical weights; the variation between seeds is reported in the article.

## File formats

- `predictions/fold{0-4}/{detector}_{val,test}.npz`: `image` (file names), `count` (boxes per image), and `xyxy`, `conf`, `cls` for all boxes in this order. `load_npz` in `analysis/fusion.py` returns them per image. Coordinates are pixels of the original image.
- Class indices 0 to 31 are the teeth 11 to 18, 21 to 28, 31 to 38 and 41 to 48 (FDI notation); 32 is bridge, 33 crown or filling, 34 implant.
- Names of additional runs: `yolo26x_s1_i960` is seed 1 at 960 px, `yolo26x_s42_i1280` is seed 42 at 1280 px, and `yolo26x_tta832` is the main model tested at 832 px.
- `radiologist_labels/radiologist_labels.xlsx`: the sheet `Contents` describes the other sheets.

## Data and licence

The radiographs are not included. AKUDENTAL and DENTEX are distributed by their authors under their own licences, which also have to be respected when the predictions and weights are used.

The code and the trained weights are released under the [AGPL-3.0](LICENSE), the licence of [Ultralytics](https://github.com/ultralytics/ultralytics), with which the detectors were trained.

## Citation

```bibtex
@unpublished{yurdakul2026wbf,
  author = {Yurdakul, Mustafa and Ulusoy, Derya and Tassoker, Melek},
  title  = {A weighted boxes fusion ensemble of {YOLO} detectors for tooth numbering and restoration detection on panoramic radiographs},
  note   = {Manuscript under review},
  year   = {2026}
}
```

Please also cite the AKUDENTAL and DENTEX datasets.

Contact: Mustafa Yurdakul, Kırıkkale University, mustafayurdakul@kku.edu.tr
