"""Evaluation harness: leakage guard, patient-level CIs, calibration. Synthetic arrays are for checking math only."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.evaluation import (
    PatientLeakageError,
    bootstrap_ci,
    check_no_patient_overlap,
    evaluate_predictions,
    expected_calibration_error,
    per_patient,
    point_metrics,
    threshold_table,
)

ROOT = Path(__file__).resolve().parents[1]


def frame(n_pos=30, n_neg=30, slices=3, signal=2.0, seed=0, split="test", prefix="P", noise=0.05):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_pos + n_neg):
        label = int(i < n_pos)
        centre = 1 / (1 + np.exp(-(signal if label else -signal)))
        for _ in range(slices):
            rows.append({"patient_id": f"{prefix}{i}", "label": label,
                         "prob": float(np.clip(centre + rng.normal(0, noise), 0.01, 0.99)), "split": split})
    return pd.DataFrame(rows)


def test_overlap_is_detected_between_any_two_splits():
    with pytest.raises(PatientLeakageError, match="P1"):
        check_no_patient_overlap({"train": ["P0", "P1"], "val": ["P2"], "test": ["P1", "P3"]})
    check_no_patient_overlap({"train": ["P0"], "val": ["P2"], "test": ["P3"]})   # clean: no error


def test_evaluate_refuses_leaky_predictions():
    df = pd.concat([frame(split="train", prefix="A"), frame(split="test", prefix="A")])
    with pytest.raises(PatientLeakageError):
        evaluate_predictions(df, n_boot=10)


def test_cli_exits_nonzero_and_writes_nothing_on_leakage(tmp_path):
    df = pd.concat([frame(split="train", prefix="A"), frame(split="test", prefix="A")])
    preds, out = tmp_path / "p.csv", tmp_path / "m.json"
    df.to_csv(preds, index=False)
    r = subprocess.run([sys.executable, "scripts/evaluate.py", "--predictions", str(preds), "--out", str(out)],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 2 and "REFUSING" in r.stderr and not out.exists()


def test_only_test_split_is_scored():
    df = pd.concat([frame(split="train", prefix="T", signal=-3.0), frame(split="test", prefix="E", signal=3.0)])
    rep = evaluate_predictions(df, n_boot=50)
    assert rep["n_patients"] == 60 and rep["metrics"]["auc_roc"] > 0.95   # train rows (inverted signal) ignored


def test_slices_are_collapsed_to_patients():
    df = frame(n_pos=5, n_neg=5, slices=7)
    pts = per_patient(df)
    assert len(pts) == 10 and len(df) == 70


def test_conflicting_labels_for_one_patient_are_an_error():
    df = pd.DataFrame({"patient_id": ["a", "a"], "label": [0, 1], "prob": [0.1, 0.9], "split": ["test"] * 2})
    with pytest.raises(ValueError, match="conflicting"):
        per_patient(df)


def test_point_metrics_hand_computed():
    labels, probs = [1, 1, 0, 0, 1], [0.9, 0.4, 0.2, 0.6, 0.8]       # tp=2 fn=1 tn=1 fp=1
    m = point_metrics(labels, probs)
    assert m["sensitivity"] == pytest.approx(2 / 3) and m["specificity"] == pytest.approx(1 / 2)
    assert m["precision"] == pytest.approx(2 / 3) and m["accuracy"] == pytest.approx(3 / 5)


def test_ci_brackets_the_point_estimate_and_shrinks_with_more_patients():
    small = per_patient(frame(n_pos=10, n_neg=10, signal=0.6, seed=1, noise=0.3))
    large = per_patient(frame(n_pos=200, n_neg=200, signal=0.6, seed=1, noise=0.3))
    ci_s, ci_l = bootstrap_ci(small, n_boot=400)["auc_roc"], bootstrap_ci(large, n_boot=400)["auc_roc"]
    assert ci_s[0] <= point_metrics(small.label, small.prob)["auc_roc"] <= ci_s[1]
    assert (ci_s[1] - ci_s[0]) > 2 * (ci_l[1] - ci_l[0])


def test_chance_level_model_has_a_ci_that_includes_0_5():
    rng = np.random.default_rng(3)
    pts = pd.DataFrame({"label": rng.integers(0, 2, 60), "prob": rng.random(60)})
    lo, hi = bootstrap_ci(pts, n_boot=500)["auc_roc"]
    assert lo < 0.5 < hi


def test_underpowered_flag_for_small_cohorts():
    assert evaluate_predictions(frame(n_pos=8, n_neg=8), n_boot=20)["underpowered"] is True
    assert evaluate_predictions(frame(n_pos=25, n_neg=25), n_boot=20)["underpowered"] is False


def test_ece_perfect_vs_overconfident():
    rng = np.random.default_rng(0)
    p = rng.random(20000)
    calibrated = (rng.random(20000) < p).astype(int)
    assert expected_calibration_error(calibrated, p) < 0.02
    assert expected_calibration_error(1 - (p > 0.5).astype(int), np.where(p > 0.5, 0.99, 0.01)) > 0.9


def test_threshold_table_trades_sensitivity_for_specificity():
    rows = threshold_table(*(lambda d: (d["label"], d["prob"]))(per_patient(frame(signal=0.5, seed=2, noise=0.3))))
    sens = [r["sensitivity"] for r in rows]
    assert sens == sorted(sens, reverse=True)


def test_cli_end_to_end_writes_metrics_json(tmp_path):
    preds, out = tmp_path / "p.csv", tmp_path / "res" / "metrics.json"
    frame().to_csv(preds, index=False)
    r = subprocess.run([sys.executable, "scripts/evaluate.py", "--predictions", str(preds), "--out", str(out),
                        "--n-boot", "50"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    rep = json.loads(out.read_text())
    assert rep["unit"] == "patient" and set(rep["ci95_patient_bootstrap"]) >= {"auc_roc", "sensitivity"}
