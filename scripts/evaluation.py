"""
Model-free evaluation: patient-level metrics with uncertainty, calibration and a leakage guard.

No torch import on purpose: it works on a CSV of predictions, so the numbers it reports can be
re-derived by anyone and cannot be influenced by model code.

Design choices that matter for honesty:
  * The unit of analysis is the PATIENT. Slice/series probabilities are averaged per patient
    first; the bootstrap then resamples patients, not slices (slices of one patient are not
    independent, so a slice-level interval would be far too narrow).
  * Evaluation refuses to run if any patient appears in more than one split.
  * With few patients the intervals are wide and `underpowered` is set; do not over-read a point estimate.
"""
from __future__ import annotations

from typing import Dict, Iterable, Mapping

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

MIN_PATIENTS_PER_CLASS = 20   # below this the report is flagged underpowered


class PatientLeakageError(ValueError):
    """The same patient appears in more than one split."""


def check_no_patient_overlap(splits: Mapping[str, Iterable]) -> None:
    names = list(splits)
    sets = {n: set(splits[n]) for n in names}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            shared = sets[a] & sets[b]
            if shared:
                raise PatientLeakageError(f"{len(shared)} patient(s) in both '{a}' and '{b}': {sorted(shared)[:5]}")


def per_patient(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse slice/series rows to one row per patient (mean probability; label must be constant)."""
    bad = df.groupby("patient_id")["label"].nunique()
    if (bad > 1).any():
        raise ValueError(f"patients with conflicting labels: {list(bad[bad > 1].index)[:5]}")
    return df.groupby("patient_id").agg(label=("label", "first"), prob=("prob", "mean")).reset_index()


def _counts(labels, probs, threshold):
    pred = probs >= threshold
    tp = int(((pred == 1) & (labels == 1)).sum())
    tn = int(((pred == 0) & (labels == 0)).sum())
    fp = int(((pred == 1) & (labels == 0)).sum())
    fn = int(((pred == 0) & (labels == 1)).sum())
    return tp, tn, fp, fn


def point_metrics(labels, probs, threshold: float = 0.5) -> Dict[str, float | None]:
    labels, probs = np.asarray(labels), np.asarray(probs, dtype=float)
    tp, tn, fp, fn = _counts(labels, probs, threshold)

    def ratio(a, b):
        return float(a / b) if b else None

    auc = float(roc_auc_score(labels, probs)) if len(set(labels.tolist())) > 1 else None
    return {
        "accuracy": ratio(tp + tn, len(labels)), "sensitivity": ratio(tp, tp + fn),
        "specificity": ratio(tn, tn + fp), "precision": ratio(tp, tp + fp),
        "f1": ratio(2 * tp, 2 * tp + fp + fn), "auc_roc": auc,
    }


def bootstrap_ci(patients: pd.DataFrame, n_boot: int = 2000, seed: int = 0, threshold: float = 0.5,
                 alpha: float = 0.05) -> Dict[str, list]:
    """Percentile CI from resampling PATIENTS with replacement (resamples lacking both classes are skipped)."""
    rng = np.random.default_rng(seed)
    labels, probs = patients["label"].to_numpy(), patients["prob"].to_numpy()
    draws: Dict[str, list] = {k: [] for k in point_metrics(labels, probs, threshold)}
    for _ in range(n_boot):
        idx = rng.integers(0, len(labels), len(labels))
        if len(set(labels[idx].tolist())) < 2:
            continue
        for k, v in point_metrics(labels[idx], probs[idx], threshold).items():
            if v is not None:
                draws[k].append(v)
    return {k: ([float(np.percentile(v, 100 * alpha / 2)), float(np.percentile(v, 100 * (1 - alpha / 2)))]
                if v else [None, None]) for k, v in draws.items()}


def expected_calibration_error(labels, probs, bins: int = 10) -> float:
    labels, probs = np.asarray(labels, dtype=float), np.asarray(probs, dtype=float)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (probs >= lo) & ((probs < hi) if hi < 1 else (probs <= hi))
        if m.any():
            ece += m.mean() * abs(probs[m].mean() - labels[m].mean())
    return float(ece)


def reliability_bins(labels, probs, bins: int = 10) -> list:
    labels, probs = np.asarray(labels, dtype=float), np.asarray(probs, dtype=float)
    edges = np.linspace(0, 1, bins + 1)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (probs >= lo) & ((probs < hi) if hi < 1 else (probs <= hi))
        if m.any():
            out.append({"bin": [float(lo), float(hi)], "n": int(m.sum()),
                        "mean_prob": float(probs[m].mean()), "observed_rate": float(labels[m].mean())})
    return out


def threshold_table(labels, probs, thresholds=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)) -> list:
    labels, probs = np.asarray(labels), np.asarray(probs, dtype=float)
    rows = []
    for t in thresholds:
        m = point_metrics(labels, probs, t)
        rows.append({"threshold": t, "sensitivity": m["sensitivity"], "specificity": m["specificity"],
                     "precision": m["precision"]})
    return rows


def evaluate_predictions(preds: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> dict:
    """
    `preds` columns: patient_id, label (0/1), prob, split ('train'|'val'|'test').
    Only the TEST split is scored. Raises PatientLeakageError if patients span splits.
    """
    missing = {"patient_id", "label", "prob", "split"} - set(preds.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    check_no_patient_overlap({s: g["patient_id"] for s, g in preds.groupby("split")})
    test = preds[preds["split"] == "test"]
    if test.empty:
        raise ValueError("no rows with split == 'test'")
    pts = per_patient(test)
    counts = pts["label"].value_counts().to_dict()
    n_pos, n_neg = int(counts.get(1, 0)), int(counts.get(0, 0))
    return {
        "unit": "patient",
        "n_patients": int(len(pts)), "n_positive": n_pos, "n_negative": n_neg,
        "underpowered": min(n_pos, n_neg) < MIN_PATIENTS_PER_CLASS,
        "threshold": 0.5,
        "metrics": point_metrics(pts["label"], pts["prob"]),
        "ci95_patient_bootstrap": bootstrap_ci(pts, n_boot=n_boot, seed=seed),
        "n_bootstrap": n_boot, "seed": seed,
        "ece": expected_calibration_error(pts["label"], pts["prob"]),
        "reliability_bins": reliability_bins(pts["label"], pts["prob"]),
        "threshold_table": threshold_table(pts["label"], pts["prob"]),
    }
