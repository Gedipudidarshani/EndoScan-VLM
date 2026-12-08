"""Shared splitting and metrics."""
import random

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def patient_split(table, min_per_class, seed=42):
    """60/20/20 train/val/test split with no patient in more than one part."""
    counts = table.drop_duplicates("patient_id")["label"].value_counts()
    if min(counts.get(0, 0), counts.get(1, 0)) < max(min_per_class, 5):
        raise SystemExit(f"Need at least {max(min_per_class, 5)} patients per class, got {counts.to_dict()}.")
    folds = [test for _, test in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(
        table, table["label"], table["patient_id"])]
    train = np.concatenate(folds[2:])
    return table.iloc[train], table.iloc[folds[1]], table.iloc[folds[0]]


def class_weights(labels, device):
    counts = torch.tensor(np.bincount(labels, minlength=2), dtype=torch.float)
    return (counts.sum() / (2 * counts.clamp(min=1))).to(device)


def binary_metrics(labels, probs):
    labels, probs = np.asarray(labels), np.asarray(probs)
    tn, fp, fn, tp = confusion_matrix(labels, probs >= 0.5, labels=[0, 1]).ravel()

    def ratio(a, b):
        return float(a / b) if b else None

    return {"n": int(len(labels)), "accuracy": ratio(tp + tn, len(labels)), "sensitivity": ratio(tp, tp + fn),
            "specificity": ratio(tn, tn + fp), "f1": ratio(2 * tp, 2 * tp + fp + fn),
            "auc_roc": float(roc_auc_score(labels, probs)) if len(set(labels)) > 1 else None}
