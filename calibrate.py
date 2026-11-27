"""Calibrate YOLO detection confidence and evaluate patient-level weighted ratios.

Workflow:
1. Run inference on the internal validation images at the paper's confidence cutoff.
2. Label each retained prediction correct/incorrect by class-aware, one-to-one IoU matching.
3. Evaluate Platt scaling with patient-grouped out-of-fold predictions, then refit on all validation predictions.
4. Apply the final calibrator to external-test predictions and compute confidence-weighted patient ratios.
5. Report the fixed paper cutoff and the separate internally optimized cutoff.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold


DEFAULT_OUTPUT = Path("calibration_results")


def load_cohort(path: Path, external: bool = False) -> dict:
    """Read an approved patient label table kept outside the public repository."""
    cohort = {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            patient_id, label = row["patient_id"].strip(), row["true_label"].strip()
            if not patient_id or patient_id in cohort or label not in {"P", "N"}:
                raise ValueError("Cohort requires unique nonempty patient IDs and labels P/N")
            if external:
                positive, negative = int(row["human_positive"]), int(row["human_negative"])
                if min(positive, negative) < 0:
                    raise ValueError("Manual gland counts must be nonnegative")
                cohort[patient_id] = (label, positive, negative)
            else:
                cohort[patient_id] = label
    labels = {value[0] if external else value for value in cohort.values()}
    if labels != {"P", "N"}:
        raise ValueError("Cohort requires both P and N labels")
    return cohort


def patient_id_from_path(path: str | Path) -> str:
    """Return the part before the first hyphen, e.g. 262-1.jpg -> 262."""
    return Path(path).stem.split("-", maxsplit=1)[0]


def load_yolo_ground_truth(label_path: Path, image_height: int, image_width: int):
    """Load a YOLO label file and return class IDs and pixel xyxy boxes."""
    classes, boxes = [], []
    if not label_path.exists():
        raise FileNotFoundError(f"Missing ground-truth label: {label_path}")

    for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
        fields = line.split()
        if not fields:
            continue
        if len(fields) != 5:
            raise ValueError(f"Invalid YOLO label at {label_path}:{line_number}: {line}")
        class_id, x_center, y_center, width, height = map(float, fields)
        x1 = (x_center - width / 2) * image_width
        y1 = (y_center - height / 2) * image_height
        x2 = (x_center + width / 2) * image_width
        y2 = (y_center + height / 2) * image_height
        classes.append(int(class_id))
        boxes.append([x1, y1, x2, y2])

    return np.asarray(classes, dtype=int), np.asarray(boxes, dtype=float).reshape(-1, 4)


def pairwise_iou(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    """Calculate pairwise IoU between two xyxy box arrays."""
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)), dtype=float)

    top_left = np.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    bottom_right = np.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    intersection = np.clip(bottom_right - top_left, 0, None).prod(axis=2)
    area1 = np.clip(boxes1[:, 2:] - boxes1[:, :2], 0, None).prod(axis=1)
    area2 = np.clip(boxes2[:, 2:] - boxes2[:, :2], 0, None).prod(axis=1)
    union = area1[:, None] + area2[None, :] - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def match_predictions(pred_boxes, pred_classes, pred_confidences, gt_boxes, gt_classes, iou_threshold):
    """Perform confidence-ordered, class-aware, one-to-one matching."""
    number_of_predictions = len(pred_boxes)
    correct = np.zeros(number_of_predictions, dtype=int)
    matched_iou = np.zeros(number_of_predictions, dtype=float)
    matched_gt_index = np.full(number_of_predictions, -1, dtype=int)
    best_iou_any = np.zeros(number_of_predictions, dtype=float)
    best_gt_class = np.full(number_of_predictions, -1, dtype=int)

    ious = pairwise_iou(pred_boxes, gt_boxes)
    if len(gt_boxes):
        best_indices = ious.argmax(axis=1)
        best_iou_any = ious[np.arange(number_of_predictions), best_indices]
        best_gt_class = gt_classes[best_indices]

    for class_id in np.unique(pred_classes):
        prediction_indices = np.flatnonzero(pred_classes == class_id)
        prediction_indices = prediction_indices[np.argsort(-pred_confidences[prediction_indices])]
        class_gt_indices = np.flatnonzero(gt_classes == class_id)
        available_gt = set(class_gt_indices.tolist())

        for prediction_index in prediction_indices:
            if len(class_gt_indices) == 0:
                continue
            same_class_ious = ious[prediction_index, class_gt_indices]
            matched_iou[prediction_index] = float(same_class_ious.max())
            candidates = [index for index in class_gt_indices if index in available_gt]
            if not candidates:
                continue
            candidate_ious = ious[prediction_index, candidates]
            best_position = int(candidate_ious.argmax())
            gt_index = int(candidates[best_position])
            iou = float(candidate_ious[best_position])
            if iou >= iou_threshold:
                correct[prediction_index] = 1
                matched_iou[prediction_index] = iou
                matched_gt_index[prediction_index] = gt_index
                available_gt.remove(gt_index)

    return correct, matched_iou, matched_gt_index, best_iou_any, best_gt_class


def prediction_kwargs(args):
    kwargs = {
        "conf": args.det_conf,
        "iou": args.nms_iou,
        "imgsz": args.imgsz,
        "max_det": args.max_det,
        "batch": args.batch,
        "save": False,
        "verbose": False,
        "stream": True,
    }
    if args.device:
        kwargs["device"] = args.device
    return kwargs


def collect_validation_predictions(model, image_dir: Path, label_dir: Path, class_names, args):
    """Run internal-validation inference and produce one calibration record per prediction."""
    records = []
    image_count = gt_count = matched_count = 0

    for result in model.predict(source=str(image_dir), **prediction_kwargs(args)):
        image_count += 1
        image_path = Path(result.path)
        image_height, image_width = result.orig_shape
        gt_classes, gt_boxes = load_yolo_ground_truth(
            label_dir / f"{image_path.stem}.txt", image_height, image_width
        )
        gt_count += len(gt_boxes)

        if result.boxes is None:
            pred_boxes = np.empty((0, 4), dtype=float)
            pred_classes = np.empty(0, dtype=int)
            pred_confidences = np.empty(0, dtype=float)
        else:
            pred_boxes = result.boxes.xyxy.cpu().numpy().astype(float)
            pred_classes = result.boxes.cls.cpu().numpy().astype(int)
            pred_confidences = result.boxes.conf.cpu().numpy().astype(float)

        match_data = match_predictions(
            pred_boxes,
            pred_classes,
            pred_confidences,
            gt_boxes,
            gt_classes,
            args.match_iou,
        )
        correct, matched_ious, matched_indices, best_ious, best_classes = match_data
        matched_count += int(correct.sum())

        for index in range(len(pred_boxes)):
            box = pred_boxes[index]
            predicted_class = int(pred_classes[index])
            records.append(
                {
                    "image": image_path.name,
                    "patient_id": patient_id_from_path(image_path),
                    "prediction_index": index,
                    "predicted_class_id": predicted_class,
                    "predicted_class": class_names[predicted_class],
                    "x1": float(box[0]),
                    "y1": float(box[1]),
                    "x2": float(box[2]),
                    "y2": float(box[3]),
                    "raw_confidence": float(pred_confidences[index]),
                    "matched_iou_same_class": float(matched_ious[index]),
                    "matched_gt_index": int(matched_indices[index]),
                    "best_iou_any_class": float(best_ious[index]),
                    "best_gt_class_id": int(best_classes[index]),
                    "correct": int(correct[index]),
                }
            )

    if not records:
        raise RuntimeError("Internal validation produced no predictions at the selected confidence threshold.")
    return records, {"images": image_count, "gt_boxes": gt_count, "matched_predictions": matched_count}


def collect_external_predictions(model, image_dir: Path, class_names, args):
    """Run external-test inference and return one record per retained prediction."""
    records = []
    image_count = 0
    for result in model.predict(source=str(image_dir), **prediction_kwargs(args)):
        image_count += 1
        image_path = Path(result.path)
        if result.boxes is None:
            continue
        boxes = result.boxes.xyxy.cpu().numpy().astype(float)
        classes = result.boxes.cls.cpu().numpy().astype(int)
        confidences = result.boxes.conf.cpu().numpy().astype(float)
        for index, (box, class_id, confidence) in enumerate(zip(boxes, classes, confidences)):
            records.append(
                {
                    "image": image_path.name,
                    "patient_id": patient_id_from_path(image_path),
                    "prediction_index": index,
                    "predicted_class_id": int(class_id),
                    "predicted_class": class_names[int(class_id)],
                    "x1": float(box[0]),
                    "y1": float(box[1]),
                    "x2": float(box[2]),
                    "y2": float(box[3]),
                    "raw_confidence": float(confidence),
                }
            )
    if not records:
        raise RuntimeError("External test produced no predictions at the selected confidence threshold.")
    return records, image_count


def logit(probabilities):
    clipped = np.clip(np.asarray(probabilities, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(clipped / (1 - clipped)).reshape(-1, 1)


def fit_platt(raw_probabilities, outcomes, seed):
    """Fit sigmoid(a * logit(p) + b) without class reweighting."""
    outcomes = np.asarray(outcomes, dtype=int)
    if len(np.unique(outcomes)) != 2:
        raise RuntimeError("Platt scaling requires both correct and incorrect validation predictions.")
    model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=2000, random_state=seed)
    model.fit(logit(raw_probabilities), outcomes)
    return model


def apply_platt(model, raw_probabilities):
    return model.predict_proba(logit(raw_probabilities))[:, 1]


def expected_calibration_error(probabilities, outcomes, number_of_bins):
    probabilities = np.asarray(probabilities, dtype=float)
    outcomes = np.asarray(outcomes, dtype=float)
    bin_indices = np.minimum((probabilities * number_of_bins).astype(int), number_of_bins - 1)
    ece = 0.0
    rows = []
    for bin_index in range(number_of_bins):
        mask = bin_indices == bin_index
        count = int(mask.sum())
        lower, upper = bin_index / number_of_bins, (bin_index + 1) / number_of_bins
        if count:
            mean_confidence = float(probabilities[mask].mean())
            empirical_accuracy = float(outcomes[mask].mean())
            gap = abs(mean_confidence - empirical_accuracy)
            ece += count / len(probabilities) * gap
        else:
            mean_confidence = empirical_accuracy = gap = None
        rows.append(
            {
                "bin": bin_index + 1,
                "lower": lower,
                "upper": upper,
                "count": count,
                "mean_confidence": mean_confidence,
                "empirical_accuracy": empirical_accuracy,
                "absolute_gap": gap,
            }
        )
    return float(ece), rows


def calibrate_internal_records(records, args):
    raw = np.asarray([record["raw_confidence"] for record in records], dtype=float)
    outcomes = np.asarray([record["correct"] for record in records], dtype=int)
    groups = np.asarray([record["patient_id"] for record in records])
    unique_groups = np.unique(groups)
    number_of_folds = min(args.cv_folds, len(unique_groups))
    if number_of_folds < 2:
        raise RuntimeError("At least two internal-validation patients are required for grouped calibration.")

    splitter = StratifiedGroupKFold(n_splits=number_of_folds, shuffle=True, random_state=args.seed)
    oof_calibrated = np.full(len(records), np.nan, dtype=float)
    fold_indices = np.full(len(records), -1, dtype=int)
    for fold, (train_indices, validation_indices) in enumerate(
        splitter.split(raw, outcomes, groups=groups), start=1
    ):
        fold_model = fit_platt(raw[train_indices], outcomes[train_indices], args.seed + fold)
        oof_calibrated[validation_indices] = apply_platt(fold_model, raw[validation_indices])
        fold_indices[validation_indices] = fold

    if np.isnan(oof_calibrated).any():
        raise RuntimeError("Some internal predictions did not receive an out-of-fold calibrated probability.")

    final_model = fit_platt(raw, outcomes, args.seed)
    final_calibrated = apply_platt(final_model, raw)
    raw_ece, raw_bins = expected_calibration_error(raw, outcomes, args.ece_bins)
    calibrated_ece, calibrated_bins = expected_calibration_error(oof_calibrated, outcomes, args.ece_bins)

    for index, record in enumerate(records):
        record["cv_fold"] = int(fold_indices[index])
        record["oof_calibrated_probability"] = float(oof_calibrated[index])
        record["final_calibrated_probability"] = float(final_calibrated[index])

    metrics = {
        "evaluation_protocol": "patient-grouped out-of-fold Platt scaling",
        "cv_folds": number_of_folds,
        "ece_bins": args.ece_bins,
        "prediction_count": len(records),
        "correct_predictions": int(outcomes.sum()),
        "incorrect_predictions": int((1 - outcomes).sum()),
        "by_predicted_class": {},
        "empirical_correctness_rate": float(outcomes.mean()),
        "raw": {
            "ece": raw_ece,
            "brier": float(brier_score_loss(outcomes, raw)),
        },
        "calibrated_oof": {
            "ece": calibrated_ece,
            "brier": float(brier_score_loss(outcomes, oof_calibrated)),
        },
        "final_platt_model": {
            "input": "logit(raw_confidence)",
            "formula": "sigmoid(coefficient * logit(raw_confidence) + intercept)",
            "coefficient": float(final_model.coef_[0, 0]),
            "intercept": float(final_model.intercept_[0]),
        },
    }
    for record in records:
        counts = metrics["by_predicted_class"].setdefault(
            record["predicted_class"], {"correct": 0, "incorrect": 0}
        )
        counts["correct" if int(record["correct"]) else "incorrect"] += 1

    bin_rows = []
    for method, rows in (("raw", raw_bins), ("calibrated_oof", calibrated_bins)):
        for row in rows:
            bin_rows.append({"method": method, **row})
    return final_model, metrics, bin_rows


def patient_metrics(true_labels, predicted_labels, p_scores):
    matrix = confusion_matrix(true_labels, predicted_labels, labels=["P", "N"])
    tp, fn, fp, tn = map(int, matrix.ravel())
    return {
        "positive_class": "P",
        "patients": len(true_labels),
        "accuracy": float(accuracy_score(true_labels, predicted_labels)),
        "f1": float(f1_score(true_labels, predicted_labels, pos_label="P", zero_division=0)),
        "auc": float(roc_auc_score([label == "P" for label in true_labels], p_scores)),
        "confusion": {"TP": tp, "FN": fn, "FP": fp, "TN": tn},
    }


def optimize_internal_patient_cutoff(records, reference_cutoff, internal_truth):
    """Select a calibrated patient cutoff by maximizing Youden index on internal patients."""
    predicted_ids = {record["patient_id"] for record in records}
    expected_ids = {str(patient_id) for patient_id in internal_truth}
    missing_ids = sorted(expected_ids - predicted_ids)
    extra_ids = sorted(predicted_ids - expected_ids)
    if missing_ids or extra_ids:
        raise RuntimeError(
            f"Internal patient image mismatch; missing IDs={missing_ids}, extra IDs={extra_ids}"
        )

    accumulators = defaultdict(lambda: {"counts": Counter(), "calibrated": Counter()})
    for record in records:
        patient = accumulators[record["patient_id"]]
        class_name = record["predicted_class"]
        patient["counts"][class_name] += 1
        patient["calibrated"][class_name] += record["calibrated_probability"]

    patient_rows = []
    for patient_id in sorted(internal_truth):
        patient = accumulators[str(patient_id)]
        positive_weight = float(patient["calibrated"]["Positive"])
        negative_weight = float(patient["calibrated"]["Negative"])
        denominator = positive_weight + negative_weight
        if denominator == 0:
            raise RuntimeError(f"Internal patient {patient_id} has no Positive/Negative gland weight.")
        patient_rows.append(
            {
                "patient_id": patient_id,
                "true_label": internal_truth[patient_id],
                "pred_normal_count": int(patient["counts"]["Normal"]),
                "pred_negative_count": int(patient["counts"]["Negative"]),
                "pred_positive_count": int(patient["counts"]["Positive"]),
                "calibrated_negative_weight": negative_weight,
                "calibrated_positive_weight": positive_weight,
                "calibrated_weighted_ratio": positive_weight / denominator,
            }
        )

    ratios = sorted({row["calibrated_weighted_ratio"] for row in patient_rows})
    # With the strict rule ratio < cutoff -> P, observed ratio values are the exact ROC decision boundaries.
    # Choosing the observed upper boundary (rather than an arbitrary interval midpoint) is reproducible and
    # preserves the corresponding boundary patient as N.
    candidates = sorted({0.0, 1.0, *ratios})
    candidate_rows = []
    for cutoff in candidates:
        true_labels = [row["true_label"] for row in patient_rows]
        predicted_labels = [
            "P" if row["calibrated_weighted_ratio"] < cutoff else "N" for row in patient_rows
        ]
        matrix = confusion_matrix(true_labels, predicted_labels, labels=["P", "N"])
        tp, fn, fp, tn = map(int, matrix.ravel())
        sensitivity = tp / (tp + fn)
        specificity = tn / (tn + fp)
        candidate_rows.append(
            {
                "cutoff": cutoff,
                "youden_index": sensitivity + specificity - 1,
                "sensitivity_P": sensitivity,
                "specificity_N": specificity,
                "accuracy": float(accuracy_score(true_labels, predicted_labels)),
                "f1_P": float(f1_score(true_labels, predicted_labels, pos_label="P", zero_division=0)),
                "TP": tp,
                "FN": fn,
                "FP": fp,
                "TN": tn,
            }
        )

    maximum_youden = max(row["youden_index"] for row in candidate_rows)
    tied = [row for row in candidate_rows if abs(row["youden_index"] - maximum_youden) <= 1e-12]
    # Deterministic tie-break: accuracy, F1(P), then proximity to the paper cutoff.
    selected = max(
        tied,
        key=lambda row: (
            row["accuracy"],
            row["f1_P"],
            -abs(row["cutoff"] - reference_cutoff),
        ),
    )
    selected_cutoff = selected["cutoff"]
    lower_ratio = max(
        (ratio for ratio in ratios if ratio < selected_cutoff),
        default=0.0,
    )
    upper_ratio = min(
        (ratio for ratio in ratios if ratio >= selected_cutoff),
        default=1.0,
    )

    for row in patient_rows:
        predicted_label = "P" if row["calibrated_weighted_ratio"] < selected_cutoff else "N"
        row["optimized_predicted_label"] = predicted_label
        row["optimized_correct"] = int(predicted_label == row["true_label"])

    true_labels = [row["true_label"] for row in patient_rows]
    predicted_labels = [row["optimized_predicted_label"] for row in patient_rows]
    p_scores = [1 - row["calibrated_weighted_ratio"] for row in patient_rows]
    optimization = {
        "selection_dataset": "internal patient cohort",
        "selection_rule": "maximize Youden index; ties: accuracy, F1(P), proximity to 0.4776",
        "classification_rule": "ratio < cutoff -> P; ratio >= cutoff -> N",
        "optimized_cutoff": selected_cutoff,
        "equivalent_cutoff_interval": f"({lower_ratio}, {upper_ratio}]",
        "youden_index": selected["youden_index"],
        "sensitivity_P": selected["sensitivity_P"],
        "specificity_N": selected["specificity_N"],
        "number_of_max_youden_candidates": len(tied),
        "internal_metrics": patient_metrics(true_labels, predicted_labels, p_scores),
    }
    return patient_rows, candidate_rows, optimization


def aggregate_external_patients(records, patient_cutoff, external_truth):
    """Aggregate raw and calibrated gland weights and evaluate the external cohort."""
    predicted_patient_ids = {record["patient_id"] for record in records}
    expected_patient_ids = {str(patient_id) for patient_id in external_truth}
    extra_ids = sorted(predicted_patient_ids - expected_patient_ids)
    if extra_ids:
        raise RuntimeError(f"External-test images contain patient IDs absent from ground truth: {extra_ids}")

    accumulators = defaultdict(lambda: {"counts": Counter(), "raw": Counter(), "calibrated": Counter()})
    for record in records:
        patient = accumulators[record["patient_id"]]
        class_name = record["predicted_class"]
        patient["counts"][class_name] += 1
        patient["raw"][class_name] += record["raw_confidence"]
        patient["calibrated"][class_name] += record["calibrated_probability"]

    patient_rows = []
    for patient_id in sorted(external_truth):
        true_label, human_positive, human_negative = external_truth[patient_id]
        patient = accumulators[str(patient_id)]
        raw_positive = float(patient["raw"]["Positive"])
        raw_negative = float(patient["raw"]["Negative"])
        calibrated_positive = float(patient["calibrated"]["Positive"])
        calibrated_negative = float(patient["calibrated"]["Negative"])
        raw_denominator = raw_positive + raw_negative
        calibrated_denominator = calibrated_positive + calibrated_negative
        if raw_denominator == 0 or calibrated_denominator == 0:
            raise RuntimeError(f"Patient {patient_id} has no predicted Positive/Negative gland weight.")
        raw_ratio = raw_positive / raw_denominator
        calibrated_ratio = calibrated_positive / calibrated_denominator
        raw_label = "P" if raw_ratio < patient_cutoff else "N"
        calibrated_label = "P" if calibrated_ratio < patient_cutoff else "N"
        human_denominator = human_positive + human_negative
        human_ratio = human_positive / human_denominator if human_denominator else 0.0
        patient_rows.append(
            {
                "patient_id": patient_id,
                "true_label": true_label,
                "human_positive": human_positive,
                "human_negative": human_negative,
                "human_positive_ratio": human_ratio,
                "pred_normal_count": int(patient["counts"]["Normal"]),
                "pred_negative_count": int(patient["counts"]["Negative"]),
                "pred_positive_count": int(patient["counts"]["Positive"]),
                "raw_negative_weight": raw_negative,
                "raw_positive_weight": raw_positive,
                "raw_weighted_ratio": raw_ratio,
                "raw_predicted_label": raw_label,
                "raw_correct": int(raw_label == true_label),
                "calibrated_negative_weight": calibrated_negative,
                "calibrated_positive_weight": calibrated_positive,
                "calibrated_weighted_ratio": calibrated_ratio,
                "calibrated_predicted_label": calibrated_label,
                "calibrated_correct": int(calibrated_label == true_label),
            }
        )

    true_labels = [row["true_label"] for row in patient_rows]
    raw_labels = [row["raw_predicted_label"] for row in patient_rows]
    calibrated_labels = [row["calibrated_predicted_label"] for row in patient_rows]
    raw_p_scores = [1 - row["raw_weighted_ratio"] for row in patient_rows]
    calibrated_p_scores = [1 - row["calibrated_weighted_ratio"] for row in patient_rows]
    metrics = {
        "patient_cutoff": patient_cutoff,
        "classification_rule": "ratio < cutoff -> P; ratio >= cutoff -> N",
        "auc_score_for_P": "1 - weighted_positive_ratio",
        "raw_confidence_weighted": patient_metrics(true_labels, raw_labels, raw_p_scores),
        "calibrated_probability_weighted": patient_metrics(
            true_labels, calibrated_labels, calibrated_p_scores
        ),
    }
    return patient_rows, metrics


def write_csv(path: Path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError(f"Cannot write an empty CSV: {path}")
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--valid-images", type=Path, required=True)
    parser.add_argument("--valid-labels", type=Path, required=True)
    parser.add_argument("--internal-patient-images", type=Path, required=True)
    parser.add_argument("--test-images", type=Path, required=True)
    parser.add_argument("--internal-cohort", type=Path, required=True)
    parser.add_argument("--external-cohort", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--det-conf", type=float, default=0.4, help="Paper's detection confidence cutoff")
    parser.add_argument("--nms-iou", type=float, default=0.7)
    parser.add_argument("--match-iou", type=float, default=0.5)
    parser.add_argument("--patient-cutoff", type=float, default=0.4776)
    parser.add_argument("--ece-bins", type=int, default=15)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0", help="Ultralytics device, e.g. 0, 1, or cpu")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def validate_inputs(args):
    for path in (
        args.model,
        args.valid_images,
        args.valid_labels,
        args.internal_patient_images,
        args.test_images,
    ):
        if not path.exists():
            raise FileNotFoundError(path)
    for value, name in (
        (args.det_conf, "det-conf"),
        (args.nms_iou, "nms-iou"),
        (args.match_iou, "match-iou"),
        (args.patient_cutoff, "patient-cutoff"),
    ):
        if not 0 < value < 1:
            raise ValueError(f"--{name} must be between 0 and 1, got {value}")
    if args.cv_folds < 2 or min(args.ece_bins, args.imgsz, args.max_det, args.batch) < 1 or args.seed < 0:
        raise ValueError("Invalid folds, bin count, image size, batch size, max detections or seed")


def main():
    args = parse_args()
    validate_inputs(args)
    internal_truth = load_cohort(args.internal_cohort)
    external_truth = load_cohort(args.external_cohort, external=True)
    if set(internal_truth) & set(external_truth):
        raise ValueError("Internal and external patient cohorts must be disjoint")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Lazy import keeps --help and syntax checks usable outside the YOLO environment.
    from ultralytics import YOLO

    print(f"Loading model: {args.model}")
    model = YOLO(args.model)
    class_names = model.names
    required_names = {"Normal", "Negative", "Positive"}
    if not required_names.issubset(set(class_names.values())):
        raise RuntimeError(f"Expected classes {sorted(required_names)}, got {class_names}")

    print("Running internal-validation inference and IoU matching...")
    internal_records, internal_counts = collect_validation_predictions(
        model, args.valid_images, args.valid_labels, class_names, args
    )
    final_calibrator, calibration_metrics, bin_rows = calibrate_internal_records(internal_records, args)
    calibration_metrics["data_counts"] = internal_counts
    calibration_metrics["detection_confidence_cutoff"] = args.det_conf
    calibration_metrics["correct_match_rule"] = (
        f"class-aware one-to-one match with IoU >= {args.match_iou}"
    )

    write_csv(args.output_dir / "internal_detection_calibration.csv", internal_records)
    write_csv(args.output_dir / "internal_calibration_bins.csv", bin_rows)
    write_json(args.output_dir / "internal_calibration_metrics.json", calibration_metrics)
    write_json(
        args.output_dir / "platt_calibration_parameters.json",
        calibration_metrics["final_platt_model"],
    )

    print("Optimizing the calibrated patient cutoff on the internal patient cohort...")
    internal_patient_records, internal_patient_image_count = collect_external_predictions(
        model, args.internal_patient_images, class_names, args
    )
    internal_patient_raw = [record["raw_confidence"] for record in internal_patient_records]
    internal_patient_calibrated = apply_platt(final_calibrator, internal_patient_raw)
    for record, calibrated_probability in zip(internal_patient_records, internal_patient_calibrated):
        record["calibrated_probability"] = float(calibrated_probability)
    internal_patient_rows, cutoff_candidates, cutoff_optimization = optimize_internal_patient_cutoff(
        internal_patient_records, args.patient_cutoff, internal_truth
    )
    cutoff_optimization["internal_images"] = internal_patient_image_count
    cutoff_optimization["internal_predictions"] = len(internal_patient_records)
    optimized_cutoff = cutoff_optimization["optimized_cutoff"]
    write_csv(args.output_dir / "internal_patient_calibrated_summary.csv", internal_patient_rows)
    write_csv(args.output_dir / "internal_cutoff_candidates.csv", cutoff_candidates)
    write_json(args.output_dir / "internal_cutoff_optimization.json", cutoff_optimization)

    print("Running external-test inference and applying the final calibrator...")
    external_records, external_image_count = collect_external_predictions(
        model, args.test_images, class_names, args
    )
    external_raw = [record["raw_confidence"] for record in external_records]
    external_calibrated = apply_platt(final_calibrator, external_raw)
    for record, calibrated_probability in zip(external_records, external_calibrated):
        record["calibrated_probability"] = float(calibrated_probability)

    patient_rows, optimized_external_metrics = aggregate_external_patients(
        external_records, optimized_cutoff, external_truth
    )
    _, paper_cutoff_external_metrics = aggregate_external_patients(
        external_records, args.patient_cutoff, external_truth
    )
    external_metrics = {
        "optimized_cutoff": optimized_cutoff,
        "optimized_cutoff_selected_on": "internal patient cohort",
        "optimized_cutoff_results": optimized_external_metrics,
        "paper_cutoff": args.patient_cutoff,
        "paper_cutoff_results": paper_cutoff_external_metrics,
    }
    external_metrics["external_images"] = external_image_count
    external_metrics["external_predictions"] = len(external_records)
    external_metrics["detection_confidence_cutoff"] = args.det_conf

    write_csv(args.output_dir / "external_detection_calibrated.csv", external_records)
    write_csv(args.output_dir / "external_patient_calibrated_summary.csv", patient_rows)
    write_json(args.output_dir / "external_patient_metrics.json", external_metrics)

    raw = calibration_metrics["raw"]
    calibrated = calibration_metrics["calibrated_oof"]
    final_metrics = optimized_external_metrics["calibrated_probability_weighted"]
    print("\nInternal validation calibration (calibrated values are patient-grouped OOF):")
    print(f"  Raw:        ECE={raw['ece']:.6f}, Brier={raw['brier']:.6f}")
    print(f"  Calibrated: ECE={calibrated['ece']:.6f}, Brier={calibrated['brier']:.6f}")
    print("\nInternal patient cutoff optimization:")
    print(
        f"  Optimized cutoff={optimized_cutoff:.9f}, Youden={cutoff_optimization['youden_index']:.6f}, "
        f"Sensitivity(P)={cutoff_optimization['sensitivity_P']:.6f}, "
        f"Specificity(N)={cutoff_optimization['specificity_N']:.6f}"
    )
    print("\nExternal calibrated confidence-weighted patient results:")
    print(
        f"  ACC={final_metrics['accuracy']:.6f}, F1(P)={final_metrics['f1']:.6f}, "
        f"AUC(P)={final_metrics['auc']:.6f}"
    )
    print(f"  Confusion (P positive): {final_metrics['confusion']}")
    print(f"\nAll outputs saved to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
