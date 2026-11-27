import sys

import infer


def test_manifest_does_not_enable_deduplication(tmp_path, monkeypatch):
    manifest = tmp_path / "tiles_manifest.csv"
    manifest.touch()
    monkeypatch.setattr(sys, "argv", ["infer.py", "--weights", "example.pt", "--source", str(tmp_path)])
    args = infer.parse_args()
    assert infer.resolve_manifest(args) == manifest
    assert args.global_dedup is False


def test_explicit_dedup_requires_a_manifest(tmp_path, monkeypatch):
    import pytest

    monkeypatch.setattr(
        sys, "argv", ["infer.py", "--weights", "example.pt", "--source", str(tmp_path), "--global-dedup"]
    )
    args = infer.parse_args()
    with pytest.raises(FileNotFoundError, match="manifest"):
        infer.resolve_manifest(args)


def test_patient_threshold_is_strict_and_auc_uses_continuous_score():
    import numpy as np

    from evaluate import classification

    result = classification(np.array([1, 1, 0, 0]), np.array([0.1, 0.5, 0.5, 0.9]), 0.5)
    assert result["confusion"] == {"TP": 1, "FN": 1, "FP": 0, "TN": 2}
    assert result["auc"] == 0.875
