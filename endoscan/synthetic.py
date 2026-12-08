"""Synthetic smoke-test data. It checks that the code runs and says NOTHING about diagnosis."""
import numpy as np
import pandas as pd
from PIL import Image

from .data import EndoDataset

SYMPTOMS = [
    "dysmenorrhea", "chronic pelvic pain", "deep dyspareunia", "lower back pain",
    "bloating", "fatigue", "heavy menstrual bleeding", "painful bowel movements",
]


def synthetic_table(n: int = 40, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    labels = np.arange(n) % 2
    # Symptoms are drawn independently of the label, so text cannot leak the answer.
    return pd.DataFrame({
        "patient_id": [f"synthetic_{i:04d}" for i in range(n)],
        "series_path": [""] * n,
        "symptoms": [", ".join(rng.choice(SYMPTOMS, 3, replace=False)) for _ in range(n)],
        "label": labels,
    })


class SyntheticDataset(EndoDataset):
    def images(self, row):
        rng = np.random.default_rng(int(row["patient_id"].split("_")[1]))
        slices = []
        for _ in range(self.num_slices):
            pixels = rng.normal(60, 20, (128, 128)).clip(0, 255)
            if row["label"] == 1:  # artificial marker, not a lesion model
                x, y = rng.integers(30, 90, 2)
                pixels[y:y + 12, x:x + 12] = 230
            slices.append(Image.fromarray(pixels.astype(np.uint8)).convert("RGB"))
        return slices
