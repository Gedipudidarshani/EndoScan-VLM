"""Measure engineering results (not diagnostic accuracy) on a prepared dataset.

    python scripts/benchmark.py --data data
"""
import argparse
import io
import json
import platform
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from PIL import Image
from transformers import DistilBertConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.explainability import generate_gradcam, is_valid_medical_scan
from backend.model import MAX_LENGTH, EndoScanVLM, preprocess


def sequence(description):
    text = description.lower()
    for key, name in ((("diff", "adc"), "Diffusion"), (("t2",), "T2"), (("t1", "lava", "disco"), "T1"),
                       (("trufi",), "Balanced SSFP")):
        if any(k in text for k in key):
            return name
    return "Other"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--figure", type=Path, default=Path("assets/dataset_overview.png"))
    args = parser.parse_args()
    index = pd.read_csv(args.data / "series_index.csv")
    index["sequence"] = index["description"].fillna("").map(sequence)
    slices = list((args.data / "processed").rglob("*.png"))
    accepted = sum(is_valid_medical_scan(Image.open(p)) for p in slices)

    # Speed does not depend on the weight values, so an untrained network is enough.
    model = EndoScanVLM(text_config=DistilBertConfig()).eval()
    ids = torch.ones(1, MAX_LENGTH, dtype=torch.long)
    times = []
    for path in slices[:21]:
        image = Image.open(io.BytesIO(path.read_bytes())).convert("RGB")
        start = time.perf_counter()
        generate_gradcam(model, preprocess(image)[None], ids, ids, image)
        times.append(time.perf_counter() - start)

    by_sequence = index.groupby("sequence")["num_slices"].sum().sort_values()
    report = {
        "patients": int(index["patient_id"].nunique()), "series": len(index), "slices": len(slices),
        "slices_by_sequence": {k: int(v) for k, v in by_sequence.items()},
        "scan_filter_accepted": accepted, "scan_filter_rejected": len(slices) - accepted,
        "parameters_millions": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
        "median_inference_with_gradcam_seconds": round(float(pd.Series(times[1:]).median()), 2),
        "device": "cpu", "threads": torch.get_num_threads(), "machine": platform.processor(),
    }
    print(json.dumps(report, indent=2))

    figure, axis = plt.subplots(figsize=(7, 3), dpi=150)
    bars = axis.barh(by_sequence.index, by_sequence.values, color="#2a78d6")
    axis.bar_label(bars, fmt="{:,.0f}", padding=4)
    axis.set_title(f"MRI slices by sequence type ({report['patients']} patients, {len(slices):,} slices)")
    axis.spines[["top", "right", "bottom"]].set_visible(False)
    axis.set_xticks([])
    axis.margins(x=0.1)
    figure.tight_layout()
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.figure)


if __name__ == "__main__":
    main()
