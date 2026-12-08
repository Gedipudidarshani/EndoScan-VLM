"""Train EndoScanVLM on real scans and symptom text.

    python scripts/train_vlm.py --csv data/clinical_labels.csv
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.model import MAX_LENGTH, TEXT_MODEL, EndoScanVLM, preprocess  # noqa: E402
from scripts.common import binary_metrics, class_weights, patient_split, seed_all  # noqa: E402
from scripts.prepare_dataset import validate  # noqa: E402


def series_images(path: Path, num_slices: int):
    """A single image, or `num_slices` slices centred in a series folder."""
    if path.is_file():
        return [path]
    files = sorted(p for p in path.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    if not files:
        raise FileNotFoundError(f"No images in {path}")
    start = max((len(files) - num_slices) // 2, 0)
    return files[start:start + num_slices]


class RealEndoScanDataset(Dataset):
    """One item per slice; `row` records which table row it came from."""

    def __init__(self, table, base: Path, tokenizer, num_slices=1):
        self.table = table.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.items = [(row, image) for row, record in self.table.iterrows()
                      for image in series_images(base / record["image_path"], num_slices)]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        row, path = self.items[index]
        record = self.table.iloc[row]
        text = self.tokenizer(str(record["symptoms"]), max_length=MAX_LENGTH, padding="max_length",
                              truncation=True, return_tensors="pt")
        return {"image": preprocess(Image.open(path).convert("RGB")), "input_ids": text["input_ids"][0],
                "attention_mask": text["attention_mask"][0], "label": int(record.get("label", 0)), "row": row}


def forward(model, batch, device):
    return model(batch["image"].to(device), batch["input_ids"].to(device), batch["attention_mask"].to(device))[0]


@torch.no_grad()
def predict_rows(model, dataset, device, batch_size=8):
    """Mean positive probability per table row."""
    model.eval()
    totals, counts = torch.zeros(len(dataset.table)), torch.zeros(len(dataset.table))
    for batch in DataLoader(dataset, batch_size=batch_size):
        probs = forward(model, batch, device).softmax(1)[:, 1].cpu()
        totals.index_add_(0, batch["row"], probs)
        counts.index_add_(0, batch["row"], torch.ones_like(probs))
    return (totals / counts).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", type=Path, default=Path("data/clinical_labels.csv"))
    parser.add_argument("--out", type=Path, default=Path("models/endoscan_best_model.pth"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--num-slices", type=int, default=5)
    parser.add_argument("--fine-tune", action="store_true", help="also update the pretrained encoders")
    parser.add_argument("--min-patients-per-class", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fusion", choices=["cross_attn", "concat"], default="cross_attn",
                        help="concat = pooled ablation baseline; train both to test whether cross-attention helps")
    args = parser.parse_args()
    seed_all(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    table = pd.read_csv(args.csv)
    validate(table, args.csv.parent)
    table["label"] = table["label"].astype(int)
    train, val, test = patient_split(table, args.min_patients_per_class, args.seed)
    tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL)
    train_set, val_set, test_set = (RealEndoScanDataset(t, args.csv.parent, tokenizer, args.num_slices)
                                    for t in (train, val, test))

    model = EndoScanVLM(pretrained=True, fusion=args.fusion).to(device)
    encoders = [model.vision_encoder.backbone, model.text_encoder.bert]
    for encoder in encoders:
        encoder.requires_grad_(args.fine_tune)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    criterion = torch.nn.CrossEntropyLoss(weight=class_weights(train["label"], device))
    loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                        drop_last=len(train_set) % args.batch_size == 1)  # BatchNorm needs more than one

    best, history = -1.0, []
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        if not args.fine_tune:
            for encoder in encoders:
                encoder.eval()
        total = 0.0
        for batch in loader:
            loss = criterion(forward(model, batch, device), batch["label"].to(device))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item()
        scores = binary_metrics(val_set.table["label"], predict_rows(model, val_set, device))
        history.append({"epoch": epoch, "train_loss": total / len(loader), "val": scores})
        print(json.dumps(history[-1]))
        if scores["auc_roc"] > best:
            best = scores["auc_roc"]
            torch.save(model.state_dict(), args.out)

    # Test patients are scored once, with the checkpoint chosen on validation patients.
    model.load_state_dict(torch.load(args.out, map_location=device, weights_only=True))
    report = {"args": {k: str(v) for k, v in vars(args).items()}, "history": history,
              "test": binary_metrics(test_set.table["label"], predict_rows(model, test_set, device))}
    args.out.with_suffix(".metrics.json").write_text(json.dumps(report, indent=2))
    print("test:", json.dumps(report["test"]))


if __name__ == "__main__":
    main()
