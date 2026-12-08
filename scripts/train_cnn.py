"""Train the image-only CNN baseline.

    python scripts/train_cnn.py --csv data/clinical_labels.csv
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.model import preprocess  # noqa: E402
from scripts.cnn import EndoScanCNN  # noqa: E402
from scripts.common import binary_metrics, class_weights, patient_split, seed_all  # noqa: E402
from scripts.prepare_dataset import validate  # noqa: E402
from scripts.train_vlm import series_images  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", type=Path, default=Path("data/clinical_labels.csv"))
    parser.add_argument("--out", type=Path, default=Path("models/endoscan_cnn.pth"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--min-patients-per-class", type=int, default=20)
    args = parser.parse_args()
    seed_all(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    table = pd.read_csv(args.csv)
    validate(table, args.csv.parent)
    table["label"] = table["label"].astype(int)

    def load(part):
        return [(preprocess(Image.open(series_images(args.csv.parent / r.image_path, 1)[0]).convert("RGB")), r.label)
                for r in part.itertuples()]

    train, val, test = (load(p) for p in patient_split(table, args.min_patients_per_class))
    model = EndoScanCNN().to(device)
    criterion = torch.nn.CrossEntropyLoss(weight=class_weights([y for _, y in train], device))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    @torch.no_grad()
    def evaluate(part):
        model.eval()
        probs = [model(x[None].to(device)).softmax(1)[0, 1].item() for x, _ in part]
        return binary_metrics([y for _, y in part], probs)

    best = -1.0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        for images, labels in DataLoader(train, batch_size=args.batch_size, shuffle=True,
                                         drop_last=len(train) % args.batch_size == 1):
            loss = criterion(model(images.to(device)), labels.to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scores = evaluate(val)
        print(f"epoch {epoch} val {json.dumps(scores)}")
        if scores["auc_roc"] > best:
            best = scores["auc_roc"]
            torch.save(model.state_dict(), args.out)
    model.load_state_dict(torch.load(args.out, map_location=device, weights_only=True))
    print("test:", json.dumps(evaluate(test)))


if __name__ == "__main__":
    main()
