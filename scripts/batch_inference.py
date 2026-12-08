"""Run the multimodal model over every row of a CSV.

    python scripts/batch_inference.py --csv data/clinical_labels.csv --out data/inference_results.csv
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.model import TEXT_MODEL, load_vlm_model  # noqa: E402
from scripts.train_vlm import RealEndoScanDataset, predict_rows  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", type=Path, default=Path("data/clinical_labels.csv"))
    parser.add_argument("--model", type=Path, default=Path("models/endoscan_best_model.pth"))
    parser.add_argument("--out", type=Path, default=Path("data/inference_results.csv"))
    parser.add_argument("--num-slices", type=int, default=5)
    args = parser.parse_args()
    if not args.model.is_file():
        raise SystemExit(f"No checkpoint at {args.model}. Train a model first.")
    table = pd.read_csv(args.csv)
    if table["symptoms"].isna().any():
        raise SystemExit("Every row needs symptom text")
    model, _ = load_vlm_model(args.model)
    # Labels are not needed for inference.
    dataset = RealEndoScanDataset(table.drop(columns="label", errors="ignore"), args.csv.parent,
                                  AutoTokenizer.from_pretrained(TEXT_MODEL), args.num_slices)
    table["score"] = predict_rows(model, dataset, "cpu")
    table["prediction"] = (table["score"] >= 0.5).astype(int)
    table[["patient_id", "series_id", "score", "prediction"]].to_csv(args.out, index=False)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
