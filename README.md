# FIMR-Net research code

FIMR-Net detects Normal, Negative and Positive glands in FOLH1-stained image tiles. Patient scores are confidence-weighted measurements of the positive gland fraction. This repository is for research use.

## Clinical dataset

The manuscript reports 227 patients in three mutually exclusive patient-level cohorts: 136 in training (60 HGAIM, 76 LGAIM), 39 in internal validation (11 HGAIM, 28 LGAIM), and 52 in the independent external test cohort (18 HGAIM, 34 LGAIM). See the [reproducibility record](docs/reproducibility.md).

The detector architecture and archived training arguments are in [configs](configs). See the [experiment commands](docs/reproducibility.md) and [controlled-access procedure](DATA_AND_MODEL_ACCESS.md).

## Install

On Linux x86-64:

```bash
conda env create -f environment.yml
conda activate fimrnet-repro
python -m pip install -r requirements.txt
```

The pinned environment specifies Python 3.9.19, PyTorch 2.4.0 and torchvision 0.19.0 built for CUDA 12.1, and Ultralytics 8.3.97. CPU inference is supported by the same build.

## Inference on the archived external tiles

Run from this repository root. Set `DATA`, `COHORT` and `MODEL` to the approved inputs described in [the access procedure](DATA_AND_MODEL_ACCESS.md).

```bash
python infer.py --weights "$MODEL" --source "$DATA/images/sensetive" \
  --conf 0.4 --iou 0.7 --imgsz 640 --batch 8 --max-det 300 \
  --patient-cutoff 0.4776 --no-global-dedup --device cpu --output-dir runs/external_raw

python evaluate.py --predictions runs/external_raw/patient_summary.csv \
  --labels "$COHORT/external_cohort.csv" --cutoff 0.4776 \
  --bootstrap 5000 --seed 42 --output runs/external_raw/metrics.json
```

Within-tile NMS runs at IoU 0.7. The default aggregation retains detections across overlapping tiles, including when a preprocessing manifest is available. The ratio is the sum of Positive confidences divided by the combined Positive and Negative confidence sums. A ratio strictly below 0.4776 is classified as HGAIM. The HGAIM ROC score is one minus the ratio. A zero denominator is recorded as `INSUFFICIENT_EVIDENCE`; evaluation requires a finite score for every patient in the supplied cohort.

For archived flat directories, the filename prefix before the first hyphen identifies the patient. For manifest input each slide ID defines one aggregation unit. Use an approved slide-to-patient mapping to combine multiple slides before deriving a patient score.

## Preprocessing and optional deduplication

Use `preprocess.py` on exported raster images (JPEG, PNG, BMP, TIFF):

```bash
python preprocess.py --input-dir "$WSI_EXPORTS" --output-dir runs/tiles \
  --scale 1.5 --tile-size 2048 --overlap 0.25 --mask-downsample 32 \
  --closing-kernel 5 --tissue-threshold 0.8 --std-threshold 15 --jpeg-quality 95

python infer.py --weights "$MODEL" --source runs/tiles --global-dedup \
  --dedup-iou 0.5 --device cpu --output-dir runs/dedup_sensitivity
```

The second command is a separate sensitivity configuration. It excludes detections centered on edge padding and greedily suppresses lower-confidence cross-tile matches from overlapping tiles on the same slide. The default is class-agnostic; `--class-aware-dedup` limits matching to the same class.

`tile_predictions.csv` records detections entering aggregation, `aggregated_detections.csv` the detections used for scoring, `duplicate_matches.csv` the cross-tile decisions, and `patient_summary.csv` the counts, confidence sums and group. `run_config.json` records the settings used. The optional Gradio demo (`requirements-demo.txt`, then `python gradio_test.py --weights "$MODEL" --device cpu`) follows the same opt-in policy and serves one slide at a time.

## Train, calibrate and compare

`train.py --focal-loss --focal-gamma 2 --focal-alpha 0.25` selects focal classification loss. Without the switch, training uses the framework's BCE classification loss. Both configurations retain the standard box regression and DFL terms. [Experiment instructions](docs/reproducibility.md) include the complete training command, the loss definition, calibration, evaluation, quality ablations and baseline comparison.
