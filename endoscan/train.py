"""Patient-level cross-validation and final training.

    python -m endoscan.train --labels labels.csv --root DATA_DIR
    python -m endoscan.train --synthetic
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader

from .data import EndoDataset, read_labels
from .model import Config, EndoScanVLM, loss_fn
from .synthetic import SyntheticDataset, synthetic_table
from .tokenizer import get_tokenizer

MIN_PATIENTS_PER_CLASS = 20


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def check_enough_data(table, folds):
    counts = table.drop_duplicates("patient_id")["label"].value_counts()
    smallest = min(counts.get(0, 0), counts.get(1, 0))
    if smallest < max(folds, MIN_PATIENTS_PER_CLASS):
        raise ValueError(f"Need at least {max(folds, MIN_PATIENTS_PER_CLASS)} patients per class; got "
                         f"{counts.to_dict()}. Metrics from fewer patients are not meaningful.")


def metrics(labels, probs, threshold=0.5):
    labels, probs = np.asarray(labels), np.asarray(probs)
    tn, fp, fn, tp = confusion_matrix(labels, probs >= threshold, labels=[0, 1]).ravel()

    def ratio(a, b):
        return float(a / b) if b else None

    return {"n": int(len(labels)), "accuracy": ratio(tp + tn, len(labels)),
            "sensitivity": ratio(tp, tp + fn), "specificity": ratio(tn, tn + fp),
            "precision": ratio(tp, tp + fp), "f1": ratio(2 * tp, 2 * tp + fp + fn),
            "auc": float(roc_auc_score(labels, probs)) if len(set(labels)) > 1 else None,
            "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]]}


def fit(config, dataset, args, device):
    model = EndoScanVLM(config, pretrained=not args.synthetic).to(device)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    counts = torch.tensor(np.bincount(dataset.table["label"], minlength=2), dtype=torch.float)
    weights = (counts.sum() / (2 * counts.clamp(min=1))).to(device)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=args.lr, weight_decay=0.05)
    # Fixed epoch count: no checkpoint is selected using held-out patients.
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    model.train()
    for epoch in range(args.epochs):
        total = 0.0
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = batch.pop("label")
            loss = loss_fn(model(**batch), labels, weights)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item() * len(labels)
        schedule.step()
        print(f"  epoch {epoch + 1}/{args.epochs} loss {total / len(dataset):.4f}")
    return model.eval()


@torch.no_grad()
def predict_all(model, dataset, device):
    probs = []
    for batch in DataLoader(dataset, batch_size=4):
        batch.pop("label")
        out = model(**{k: v.to(device) for k, v in batch.items()})
        probs += out["logits"].softmax(1)[:, 1].cpu().tolist()
    return probs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--labels")
    source.add_argument("--synthetic", action="store_true", help="smoke test only")
    parser.add_argument("--root", default=".")
    parser.add_argument("--out", default="runs/latest")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    seed_all(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.synthetic:
        config = Config(vision_model="vit_tiny_patch16_224", text_model="tiny", dim=64, heads=4,
                        image_size=64, num_slices=2, max_length=32, freeze_encoders=False)
        table, dataset_class = synthetic_table(), SyntheticDataset
    else:
        config = Config()
        table, dataset_class = read_labels(args.labels), EndoDataset
        check_enough_data(table, args.folds)

    tokenizer = get_tokenizer(config.text_model)

    def make(rows, augment=False):
        return dataset_class(rows, tokenizer, args.root, config.num_slices,
                             config.image_size, config.max_length, augment)

    probs = np.zeros(len(table))
    splitter = StratifiedGroupKFold(args.folds, shuffle=True, random_state=args.seed)
    for fold, (train_idx, test_idx) in enumerate(splitter.split(table, table["label"], table["patient_id"])):
        print(f"fold {fold + 1}/{args.folds}")
        model = fit(config, make(table.iloc[train_idx], augment=True), args, device)
        probs[test_idx] = predict_all(model, make(table.iloc[test_idx]), device)

    report = {"data": "SYNTHETIC - not clinical evidence" if args.synthetic else "labelled patient data",
              "protocol": f"{args.folds}-fold patient-level cross-validation, pooled out-of-fold",
              "seed": args.seed, **metrics(table["label"], probs)}

    print("final model on all data")
    final = fit(config, make(table, augment=True), args, device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"config": config.to_dict(), "state_dict": final.state_dict(),
                "synthetic": args.synthetic}, out / "model.pt")
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
