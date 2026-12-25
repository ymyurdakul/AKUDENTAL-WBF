# Result files

| File | Content |
|---|---|
| `Supplementary_Data_1.xlsx` | Supplementary Data 1 of the article |
| `coco_41models.json` | mAP50–95, mAP50, mAP75 and AP of each class for the 41 detectors in each fold, validation and test |
| `table4.json`, `table5.json`, `table7.json` | Values of Tables 4, 5 and 7 before rounding |
| `fusion_val_grid.json` | Validation mAP50–95 of every fusion rule, number of detectors and parameter |
| `fusion_test.json` | Test results of the setting of each rule with the best validation score |
| `random5.csv` | Ensembles of five randomly drawn detectors |
| `tta.json` | Test-time augmentation with three and five input sizes |
| `seeds_*.csv`, `seeds_*.json` | Repeated training with other seeds: single detectors, ensembles, confidence intervals and operating points |
| `val_f1_threshold.csv` | Confidence threshold with the highest validation F1 for each fusion threshold |
| `stats_main.json` | Paired bootstrap, McNemar tests and operating points |
| `clinical.json` | Charting outcomes on AKUDENTAL with 95% confidence intervals |
| `dentex_table.json` | Results on DENTEX in each fold |
| `latency.json` | Processing times in milliseconds |

Abbreviations: `map`, mAP50–95; `m50`, mAP50; `m75`, mAP75; `sd`, standard deviation of the five folds; `d`, difference from YOLO26x; `lo` and `hi`, limits of the 95% confidence interval; `thr`, confidence threshold; `par`, IoU threshold, or sigma for Gaussian Soft-NMS; `K`, number of detectors.
