"""Evaluate aligned patient scores, optional baseline scores and manual measurements."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def classification(truth, scores, cutoff):
    predicted = scores < cutoff
    positive = truth == 1
    tp = int(np.sum(positive & predicted))
    fn = int(np.sum(positive & ~predicted))
    fp = int(np.sum(~positive & predicted))
    tn = int(np.sum(~positive & ~predicted))
    return {
        "confusion": {"TP": tp, "FN": fn, "FP": fp, "TN": tn},
        "accuracy": ratio(tp + tn, len(truth)),
        "sensitivity": ratio(tp, tp + fn),
        "specificity": ratio(tn, tn + fp),
        "ppv": ratio(tp, tp + fp),
        "npv": ratio(tn, tn + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "auc": float(roc_auc_score(truth, -scores)),
    }


def agreement(auto, manual):
    pairs = np.column_stack((auto, manual))
    patient_means = pairs.mean(axis=1)
    method_means = pairs.mean(axis=0)
    grand = pairs.mean()
    n = len(pairs)
    ms_patient = 2 * np.var(patient_means, ddof=1)
    ms_method = n * np.var(method_means, ddof=1)
    residual = pairs - patient_means[:, None] - method_means + grand
    ms_error = np.sum(residual**2) / (n - 1)
    diff = auto - manual
    bias = float(diff.mean())
    spread = float(diff.std(ddof=1))
    return {
        "pearson": float(np.corrcoef(auto, manual)[0, 1]) if np.ptp(auto) and np.ptp(manual) else None,
        "icc_absolute_agreement_single": ratio(
            ms_patient - ms_error, ms_patient + ms_error + 2 * (ms_method - ms_error) / n
        ),
        "mae": float(np.mean(np.abs(diff))),
        "rmse": float(np.sqrt(np.mean(diff**2))),
        "bias": bias,
        "loa_lower": bias - 1.96 * spread,
        "loa_upper": bias + 1.96 * spread,
    }


def intervals(point, samples):
    result = {}
    for name, value in point.items():
        if isinstance(value, dict):
            continue
        defined = [row[name] for row in samples if row[name] is not None]
        result[name] = {
            "ci95": np.percentile(defined, [2.5, 97.5]).tolist() if defined else None,
            "defined_resamples": len(defined),
        }
    return result


def read_table(path):
    rows = {}
    with path.open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            key = row["patient_id"].strip()
            if not key or key in rows:
                raise ValueError("Each input must contain one row per unique, nonempty patient ID")
            rows[key] = row
    if not rows:
        raise ValueError("Patient table is empty")
    return rows


def score_column(rows, column):
    values = np.array([float(row[column]) for row in rows])
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError(f"{column} must contain finite values in [0, 1]")
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--labels", type=Path, help="Optional separate patient_id,true_label table")
    parser.add_argument("--score-column", default="weighted_positive_ratio")
    parser.add_argument("--cutoff", type=float, default=0.4776)
    parser.add_argument("--comparison-column", help="Aligned baseline ratio or 1 minus its P probability")
    parser.add_argument("--comparison-predictions", type=Path, help="Optional separate baseline patient CSV")
    parser.add_argument("--comparison-cutoff", type=float, help="Baseline decision cutoff selected without test data")
    parser.add_argument("--manual-column", help="Paired manual gland ratio in the prediction table")
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.bootstrap < 1 or not 0 <= args.cutoff <= 1 or args.seed < 0:
        parser.error("invalid bootstrap count, seed or cutoff")
    if bool(args.comparison_column) != (args.comparison_cutoff is not None):
        parser.error("supply both comparison column and comparison cutoff")
    if args.comparison_predictions and not args.comparison_column:
        parser.error("--comparison-predictions requires --comparison-column")
    if args.comparison_cutoff is not None and not 0 <= args.comparison_cutoff <= 1:
        parser.error("comparison cutoff must be in [0, 1]")

    predictions = read_table(args.predictions)
    labels = read_table(args.labels) if args.labels else predictions
    if predictions.keys() != labels.keys():
        raise ValueError("Predictions and labels must cover exactly the same patients")
    ids = sorted(labels)
    truth_labels = [labels[key]["true_label"] for key in ids]
    if set(truth_labels) != {"P", "N"}:
        raise ValueError("Both P and N labels are required")
    truth = np.array([label == "P" for label in truth_labels], dtype=int)
    rows = [predictions[key] for key in ids]
    scores = score_column(rows, args.score_column)
    comparison = None
    if args.comparison_column:
        baseline_rows = read_table(args.comparison_predictions) if args.comparison_predictions else predictions
        if baseline_rows.keys() != labels.keys():
            raise ValueError("Baseline predictions must cover exactly the same patients")
        comparison = score_column([baseline_rows[key] for key in ids], args.comparison_column)
    manual = score_column(rows, args.manual_column) if args.manual_column else None
    strata = [np.flatnonzero(truth == label) for label in (0, 1)]
    rng = np.random.default_rng(args.seed)
    point = classification(truth, scores, args.cutoff)
    comparison_point = (
        classification(truth, comparison, args.comparison_cutoff) if comparison is not None else None
    )
    samples, comparison_samples, differences = [], [], []
    for _ in range(args.bootstrap):
        idx = np.concatenate([rng.choice(group, size=len(group), replace=True) for group in strata])
        first = classification(truth[idx], scores[idx], args.cutoff)
        samples.append(first)
        if comparison is not None:
            second = classification(truth[idx], comparison[idx], args.comparison_cutoff)
            comparison_samples.append(second)
            differences.append({"auc": first["auc"] - second["auc"]})
    report = {
        "patients": len(truth),
        "cutoff": args.cutoff,
        "positive_class": "P",
        "rule": "score < cutoff; ROC score = 1 - score",
        "bootstrap": args.bootstrap,
        "seed": args.seed,
        "classification": point,
        "classification_stratified_percentile_ci": intervals(point, samples),
    }
    if comparison is not None:
        delta = {"auc": point["auc"] - comparison_point["auc"]}
        report["comparison"] = {
            "cutoff": args.comparison_cutoff,
            "classification": comparison_point,
            "classification_stratified_percentile_ci": intervals(comparison_point, comparison_samples),
            "main_minus_comparison": delta,
            "paired_stratified_percentile_ci": intervals(delta, differences),
        }
    if manual is not None:
        paired_rng = np.random.default_rng(args.seed)
        paired = []
        for _ in range(args.bootstrap):
            idx = paired_rng.integers(len(rows), size=len(rows))
            paired.append(agreement(scores[idx], manual[idx]))
        point_agreement = agreement(scores, manual)
        report["agreement"] = point_agreement
        report["agreement_paired_percentile_ci"] = intervals(point_agreement, paired)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
