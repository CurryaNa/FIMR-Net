"""Replay the historical count-based quality-filter analysis."""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score

if __package__:
    from .calibrate import load_cohort
else:
    from calibrate import load_cohort

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def natural_key(value: str):
    return (not value.isdigit(), int(value) if value.isdigit() else value)


def list_patient_images(source_dir: Path) -> list[tuple[str, Path]]:
    records = []
    for patient_dir in sorted(
        (path for path in source_dir.iterdir() if path.is_dir()),
        key=lambda path: natural_key(path.name),
    ):
        for image_path in sorted(patient_dir.iterdir()):
            if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTENSIONS:
                records.append((patient_dir.name, image_path))
    return records


def save_patient_summary(patient_counts, output_path: Path) -> list[dict]:
    rows = []
    with output_path.open("w", newline="", encoding="utf-8-sig") as file:
        fieldnames = [
            "patient_id",
            "tile_count",
            "normal",
            "negative",
            "positive",
            "staining_ratio",
        ]
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for patient_id in sorted(patient_counts, key=natural_key):
            counts = patient_counts[patient_id]
            negative = counts["Negative"]
            positive = counts["Positive"]
            denominator = negative + positive
            row = {
                "patient_id": patient_id,
                "tile_count": counts["tiles"],
                "normal": counts["Normal"],
                "negative": negative,
                "positive": positive,
                "staining_ratio": f"{positive / denominator if denominator else 0.0:.6f}",
            }
            writer.writerow(row)
            rows.append(row)
    return rows


def run_experiment(model, setting: str, source_dir: Path, args: argparse.Namespace):
    records = list_patient_images(source_dir)
    if not records:
        raise FileNotFoundError(f"实验目录内没有切片：{source_dir}")

    setting_dir = args.output_dir / setting
    setting_dir.mkdir(parents=True, exist_ok=True)
    tile_csv_part = setting_dir / "tile_detection_counts.csv.part"
    tile_csv = setting_dir / "tile_detection_counts.csv"
    patient_counts = defaultdict(Counter)

    print(f"\n[{setting}] 开始推理，共 {len(records)} 张切片")
    with tile_csv_part.open("w", newline="", encoding="utf-8-sig") as file:
        fieldnames = [
            "patient_id",
            "tile_name",
            "normal",
            "negative",
            "positive",
            "staining_ratio",
        ]
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        # 每位患者是一个独立源目录，避免一次性将数千张大图载入内存。
        record_lookup = {path.resolve(): patient for patient, path in records}
        selected_paths = {path.resolve() for _, path in records}
        patient_dirs = []
        for patient_id, image_path in records:
            item = (patient_id, image_path.parent)
            if item not in patient_dirs:
                patient_dirs.append(item)

        completed = 0
        for expected_patient, patient_dir in patient_dirs:
            results = model.predict(
                source=patient_dir,
                conf=args.conf,
                device=args.device,
                save=False,
                show=False,
                verbose=False,
                stream=True,
            )
            for result in results:
                source_path = Path(result.path).resolve()
                if source_path not in selected_paths:
                    continue
                patient_id = record_lookup.get(source_path, expected_patient)
                class_ids = result.boxes.cls.tolist() if result.boxes is not None else []
                labels = [model.names[int(class_id)] for class_id in class_ids]
                counts = Counter(labels)
                normal = counts.get("Normal", 0)
                negative = counts.get("Negative", 0)
                positive = counts.get("Positive", 0)
                denominator = negative + positive
                ratio = positive / denominator if denominator else 0.0

                patient_counts[patient_id].update(
                    {
                        "tiles": 1,
                        "Normal": normal,
                        "Negative": negative,
                        "Positive": positive,
                    }
                )
                writer.writerow(
                    {
                        "patient_id": patient_id,
                        "tile_name": source_path.name,
                        "normal": normal,
                        "negative": negative,
                        "positive": positive,
                        "staining_ratio": f"{ratio:.6f}",
                    }
                )
                file.flush()

                completed += 1
                if completed % 50 == 0 or completed == len(records):
                    print(f"[{setting}] {completed}/{len(records)}")

    if completed != len(records):
        raise RuntimeError(
            f"{setting} 预期处理 {len(records)} 张，实际处理 {completed} 张"
        )
    tile_csv_part.replace(tile_csv)
    patient_rows = save_patient_summary(
        patient_counts, setting_dir / "patient_summary.csv"
    )
    print(f"[{setting}] 完成，汇总 {len(patient_rows)} 位患者")
    return patient_rows, completed



def evaluate(setting: str, patient_rows: list[dict], ground_truth, cutoff):
    by_patient = {row["patient_id"]: row for row in patient_rows}
    zero_tile_patients = sorted(set(ground_truth) - set(by_patient), key=natural_key)
    # 极严格的筛选可能移除某位患者的全部切片。此时检测数均为 0，
    # 染色比例按既定的零分母规则记为 0，并仍纳入患者级评测。
    for patient_id in zero_tile_patients:
        by_patient[patient_id] = {
            "patient_id": patient_id,
            "tile_count": 0,
            "normal": 0,
            "negative": 0,
            "positive": 0,
            "staining_ratio": "0.000000",
        }
    matched_ids = sorted(ground_truth, key=natural_key)

    y_true = [1 if ground_truth[patient_id] == "P" else 0 for patient_id in matched_ids]
    ratios = [float(by_patient[patient_id]["staining_ratio"]) for patient_id in matched_ids]
    # 用户定义：ratio > 0.4776 为 N，否则为 P。P 是 F1/AUC 的正类。
    y_pred = [0 if ratio > cutoff else 1 for ratio in ratios]
    p_scores = [1.0 - ratio for ratio in ratios]
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    details = []
    for patient_id, truth, ratio, prediction in zip(
        matched_ids, y_true, ratios, y_pred
    ):
        row = by_patient[patient_id]
        details.append(
            {
                "setting": setting,
                "patient_id": patient_id,
                "ground_truth": "P" if truth else "N",
                "negative": row["negative"],
                "positive": row["positive"],
                "staining_ratio": f"{ratio:.6f}",
                "prediction": "P" if prediction else "N",
                "correct": int(truth == prediction),
            }
        )

    extra = sorted(set(by_patient) - set(ground_truth), key=natural_key)
    metrics = {
        "setting": setting,
        "tile_count": sum(int(row["tile_count"]) for row in patient_rows),
        "evaluated_patients": len(matched_ids),
        "excluded_without_ground_truth": ";".join(map(str, extra)),
        "zero_tile_patients": ";".join(map(str, zero_tile_patients)),
        "threshold": cutoff,
        "accuracy": f"{accuracy_score(y_true, y_pred):.6f}",
        "auc": f"{roc_auc_score(y_true, p_scores):.6f}",
        "f1_P": f"{f1_score(y_true, y_pred, pos_label=1):.6f}",
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
    return metrics, details


def write_csv_atomic(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    temporary = path.with_suffix(path.suffix + ".part")
    with temporary.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--tiles", type=Path, help="Pre-filtered tiles with one directory per patient")
    source.add_argument("--archived-summary", type=Path, help="Replay an original patient_summary.csv")
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--setting", required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--cutoff", type=float, default=0.4776)
    args = parser.parse_args()
    if Path(args.setting).name != args.setting or args.setting in {"", ".", ".."}:
        parser.error("setting must be a directory name")
    truth = load_cohort(args.cohort)
    if args.tiles:
        if args.model is None or not args.model.is_file():
            parser.error("--tiles requires an existing --model")
        from ultralytics import YOLO

        patient_rows, _ = run_experiment(YOLO(args.model), args.setting, args.tiles, args)
    else:
        with args.archived_summary.open(encoding="utf-8-sig", newline="") as file:
            patient_rows = list(csv.DictReader(file))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if len({row["patient_id"] for row in patient_rows}) != len(patient_rows):
        raise ValueError("Duplicate patient IDs in quality summary")
    metrics, details = evaluate(args.setting, patient_rows, truth, args.cutoff)
    write_csv_atomic(args.output_dir / "evaluation_metrics.csv", [metrics], list(metrics))
    write_csv_atomic(args.output_dir / "patient_classifications.csv", details, list(details[0]))


if __name__ == "__main__":
    main()
