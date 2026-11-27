# Experiment records and commands

Run commands from the release root. `MODEL` is the study checkpoint in the [checkpoint register](../checkpoints/README.md), `DATA` is the approved tile dataset, and `COHORT` is the approved metadata bundle. `MODEL`, `DATA`, and `COHORT` should be absolute paths. Use the [access procedure](../DATA_AND_MODEL_ACCESS.md) before obtaining study files. Commands produce patient-level outputs and should be run in an approved environment.

## Cohort roles

The membership audit used the original detector image lists and archived patient-analysis image directories. The role names below distinguish detector and patient-level experiments.

| Role | Original collection | Patients | Images |
| --- | --- | ---: | ---: |
| Detector training | `train.txt` | 176 | 1035 |
| Detector validation / gland confidence calibration | `valid.txt` | 19 | 113 |
| Detector test | `test.txt` | 35 | 204 |
| Patient threshold development | `images/dev` | 39 | 267 |
| External patient evaluation | `images/sensetive` | 52 | 653 |

The three detector splits are disjoint at patient level. The 39-case development group includes 20 detector-training and all 19 detector-validation patients. The external group includes all 35 detector-test patients and has no patient overlap with detector training, detector validation or the 39-case group. The 39-case threshold fit is an internal analysis. The two test populations are related and should not be described as independent of one another. The row-level membership tables belong in the controlled bundle.

## Model architecture and training

The [YOLOv12n model YAML](../configs/yolo12n-fimr.yaml) matches the stored checkpoint backbone, head, scales and class count. The detector uses P3, P4 and P5 outputs with strides 8, 16 and 32. Class indices are 0 Normal, 1 Negative and 2 Positive. [Archived training arguments](../configs/train28.archived.yaml) retain the recorded settings after replacing private paths and omitting the generated output directory. These include image size 896, SGD, batch 16, 150 epochs, seed 0, learning rate 0.01, weight decay 0.0005, disabled AMP and mosaic disabled for the last 10 epochs.

The released Focal Loss configuration is selected by `--focal-loss`. It uses gamma 2 and alpha 0.25, as recorded in the checkpoint metadata and archived arguments. For each anchor and class, it multiplies BCE with logits by `alpha_t * (1 - p_t)^gamma`, where `p_t = y*p + (1-y)*(1-p)`, `alpha_t = y*alpha + (1-y)*(1-alpha)`, `p` is the sigmoid probability, and `y` is the task-aligned soft target. The framework sums the elementwise classification terms and divides by the target-score sum clamped at one. Box regression, DFL and their weights follow the standard detector criterion.

```bash
python train.py --model-config configs/yolo12n-fimr.yaml \
  --pretrained "$INIT" --data "$DATASET_YAML" --imgsz 896 \
  --epochs 150 --batch 16 --close-mosaic 10 --workers 8 \
  --optimizer SGD --seed 0 --device 0 --name fimrnet_focal \
  --focal-loss --focal-gamma 2 --focal-alpha 0.25
```

`INIT` is the approved initialization file and `DATASET_YAML` maps the detector lists and class names from the controlled bundle. The focal configuration supports one device and writes `loss_config.json` to its run directory. To train the BCE comparator, omit the three focal options and use `--name fimrnet_bce`. The archived arguments YAML records provenance. The checkpoint metadata establishes the recorded focal settings; the historical criterion source would be needed to verify implementation-level equivalence.

## External uncalibrated analysis

See the [README](../README.md#inference-on-the-archived-external-tiles) for commands to score the approved archived tiles. The supplied configuration uses 640-pixel inference, confidence 0.4, within-tile NMS IoU 0.7, maximum 300 detections per tile, batch 8, cross-tile duplicates retained, and cutoff 0.4776. Supplying a tile manifest does not activate cross-tile deduplication. For deduplication sensitivity analyses, use `--global-dedup` with a separate output directory. Exact reproduction of the manuscript table requires the corresponding approved input manifest and original run record.

## Gland confidence calibration

```bash
python calibrate.py --model "$MODEL" \
  --valid-images "$DATA/images/valid" --valid-labels "$DATA/labels/valid" \
  --internal-patient-images "$DATA/images/dev" --test-images "$DATA/images/sensetive" \
  --internal-cohort "$COHORT/internal_cohort.csv" --external-cohort "$COHORT/external_cohort.csv" \
  --det-conf 0.4 --nms-iou 0.7 --match-iou 0.5 --patient-cutoff 0.4776 \
  --ece-bins 15 --cv-folds 5 --seed 42 --imgsz 640 --batch 8 --max-det 300 \
  --device cpu --output-dir runs/calibration
```

The target is whether a detector prediction makes a class-aware one-to-one match to a manual gland annotation at IoU ≥ 0.5. The script matches retained detections in confidence order. It fits logistic regression on the logit of raw detection confidence and evaluates ECE (15 equal-width bins) and Brier score on stratified, patient-grouped out-of-fold predictions. It refits on all detector-validation predictions and writes the fitted coefficient and intercept to `platt_calibration_parameters.json`.

The refitted probabilities replace the detector confidence weights in the patient ratio. The script reports the fixed cutoff of 0.4776 and, separately, the cutoff that maximizes Youden index on the 39 internal patients. Detector-confidence calibration measures detection correctness under the matching rule.

## Scoring, uncertainty and agreement

```bash
python evaluate.py --predictions "$COHORT/external_patient_calibrated_summary.csv" \
  --score-column raw_weighted_ratio --cutoff 0.4776 \
  --comparison-column calibrated_weighted_ratio --comparison-cutoff 0.4776 \
  --manual-column human_positive_ratio --bootstrap 5000 --seed 42 \
  --output runs/archived_external_metrics.json
```

The script reports confusion counts, ACC, sensitivity, specificity, PPV, NPV, F1 and continuous-score ROC-AUC. Classification intervals use class-stratified patient bootstrap sampling. A comparison uses the same draws for paired AUC differences. Agreement uses a separate paired, unstratified patient bootstrap and reports Pearson correlation, two-way single-measure absolute-agreement ICC, MAE, RMSE, bias and Bland–Altman limits (automatic minus manual, sample SD). Undefined bootstrap metrics are counted and excluded from their individual intervals. These are the analysis definitions in this release; match them to the original manuscript's analysis before reporting the intervals or limits as reproduced.

## Quality-filter ablations and sensitivity

This is the historical count-based quality analysis. It uses confidence 0.25, a zero ratio when no Positive or Negative glands were retained, and P when ratio ≤ 0.4776. Keep it separate from the weighted primary protocol.

```bash
python quality_analysis.py --tiles "$QUALITY_TILES/$SETTING" --setting "$SETTING" \
  --model "$MODEL" --cohort "$COHORT/external_cohort.csv" --conf 0.25 \
  --cutoff 0.4776 --device cpu --output-dir "runs/quality/$SETTING"
```

Use the original pre-filtered per-patient tiles for the named setting, or pass `--archived-summary "$QUALITY_ARCHIVE/$SETTING/patient_summary.csv"` in place of `--tiles` to replay the original summary. The recovered settings are:

| Sensitivity axis | Setting names |
| --- | --- |
| Tissue coverage, gray SD fixed at 15 | `tissue_coverage_ge_0p6__std_ge_15`, `tissue_coverage_ge_0p7__std_ge_15`, `tissue_coverage_ge_0p8__std_ge_15`, `tissue_coverage_ge_0p9__std_ge_15` |
| Gray SD, tissue coverage fixed at 0.8 | `gray_std_ge_10__tissue_coverage_ge_0p8`, `gray_std_ge_15__tissue_coverage_ge_0p8`, `gray_std_ge_20__tissue_coverage_ge_0p8`, `gray_std_ge_25__tissue_coverage_ge_0p8` |
| Single-filter ablations | `only_gray_std_ge_15`, `only_tissue_coverage_ge_0p8` |

The full and both-filters-off rows from the manuscript and the Normal-class and weighting ablations still require row-to-run evidence.

## Baseline comparison

Use one row per approved patient ID with a lower-is-HGAIM score in the baseline table. For a probabilistic classifier, export `baseline_ratio = 1 - prob_HGAIM` and transform its prespecified threshold to the same scale. Confirm the equality rule and preserve the originally exported decisions if any score falls exactly on the threshold.

```bash
python evaluate.py --predictions runs/external_raw/patient_summary.csv \
  --labels "$COHORT/external_cohort.csv" --cutoff 0.4776 \
  --comparison-predictions "$BASELINE_CSV" --comparison-column baseline_ratio \
  --comparison-cutoff "$BASELINE_CUTOFF" --bootstrap 5000 --seed 42 \
  --output runs/baseline_comparison.json
```

Recovered CTransPath and RetCCL exports each cover the same 52 IDs. Their recorded probability cutoffs are 0.6176141500473022 and 0.6588138341903687, respectively. These are additional archived comparator runs, separate from the baseline rows in the current manuscript. Their encoder and patient-classifier weights and extraction logs are still needed for end-to-end reproduction.

| Manuscript comparison | Open evidence required to give exact commands |
| --- | --- |
| Detector comparison (DETR and YOLOv5/v8/v11/v11+FL/v12+FL) | Per-row training/validation logs, actual criterion variants, checkpoint identities and metric settings |
| Patient-level DETR | Exact architecture (DETR vs RT-DETR), checkpoint, aggregation, threshold and aligned exported predictions |
| MedMamba and Qwen3.5-27B | Training/inference revisions, weights, patient splits, preprocessing, scoring and archived predictions |
| Gemini-3-Pro, GPT-5.2, Qwen3-VL-235B | Exact model snapshot or access date, prompts, image prompt protocol, decoding settings, output parser and responses |
| Pathologist comparison | Approved per-patient decisions and quantitative measurements, with analysis unit and statistical protocol |

The paired comparison command reproduces scoring from aligned exports when those inputs are supplied. Recover the original launch and outputs for each reported row before labeling a new training or inference pipeline an exact reproduction.
