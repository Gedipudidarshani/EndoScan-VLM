"""DICOM indexing, preprocessing, and the labelled multimodal dataset."""
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
import torch
from PIL import Image
from torch.utils.data import Dataset

# Preferred sequences for pelvic endometriosis review, best first.
PREFERRED = ("sag t2", "t2_blade", "ax t2", "t2 fse", "t1 dixon ax_w", "t1 dixon ax gado_f")
REQUIRED_COLUMNS = ["patient_id", "series_path", "symptoms", "label"]


def normalize(pixels: np.ndarray) -> np.ndarray:
    """Percentile-window raw MRI intensities to uint8."""
    pixels = pixels.astype(np.float32)
    low, high = np.percentile(pixels, (1, 99))
    if high <= low:
        return np.zeros(pixels.shape, dtype=np.uint8)
    return (np.clip((pixels - low) / (high - low), 0, 1) * 255).astype(np.uint8)


def read_dicom(path) -> Image.Image:
    return Image.fromarray(normalize(pydicom.dcmread(path).pixel_array)).convert("RGB")


def slice_order(path: Path):
    header = pydicom.dcmread(path, stop_before_pixels=True)
    return (int(header.get("InstanceNumber") or 0), path.name)


def load_series(series_dir, num_slices: int = 8) -> list:
    """Return `num_slices` images evenly spaced through the central 80% of a series."""
    files = sorted(Path(series_dir).glob("*.dcm"), key=slice_order)
    if not files:
        raise FileNotFoundError(f"No .dcm files in {series_dir}")
    last = len(files) - 1
    picks = np.linspace(0.1 * last, 0.9 * last, num_slices).round().astype(int)
    return [read_dicom(files[i]) for i in picks]


def to_tensor(image: Image.Image, size: int = 224) -> torch.Tensor:
    """Pad to square (keeps anatomy proportions), resize, scale to [-1, 1]."""
    side = max(image.size)
    canvas = Image.new("RGB", (side, side))
    canvas.paste(image, ((side - image.width) // 2, (side - image.height) // 2))
    array = np.asarray(canvas.resize((size, size), Image.BILINEAR), dtype=np.float32)
    return torch.from_numpy(array / 127.5 - 1).permute(2, 0, 1)


def index_dataset(root) -> pd.DataFrame:
    """One row per DICOM series. Reads no patient names or identifiers."""
    root = Path(root)
    rows = []
    for series in sorted({p.parent for p in root.rglob("*.dcm")}):
        files = list(series.glob("*.dcm"))
        header = pydicom.dcmread(files[0], stop_before_pixels=True)
        relative = series.relative_to(root)
        patient = next((p for p in relative.parts if p.lower().startswith("patient")), relative.parts[0])
        rows.append({
            "patient_id": patient,
            "series_path": relative.as_posix(),
            "description": str(header.get("SeriesDescription", "")),
            "num_slices": len(files),
        })
    return pd.DataFrame(rows)


def pick_series(index: pd.DataFrame) -> pd.DataFrame:
    """Choose one series per patient according to PREFERRED."""
    def rank(description):
        text = description.lower()
        return next((i for i, key in enumerate(PREFERRED) if key in text), len(PREFERRED))

    ranked = index.assign(rank=index["description"].map(rank))
    ranked = ranked.sort_values(["patient_id", "rank", "series_path"])
    return ranked.groupby("patient_id", as_index=False).first().drop(columns="rank")


def read_labels(csv_path) -> pd.DataFrame:
    """Load and strictly validate the training table. Missing labels are an error."""
    table = pd.read_csv(csv_path)
    missing = [c for c in REQUIRED_COLUMNS if c not in table.columns]
    if missing:
        raise ValueError(f"Labels file is missing columns: {missing}")
    if table[REQUIRED_COLUMNS].isna().any().any():
        raise ValueError("Labels file has empty cells. Every patient needs a confirmed label and symptom text.")
    if not table["label"].isin([0, 1]).all():
        raise ValueError("label must be 0 (no endometriosis) or 1 (endometriosis)")
    if table.groupby("patient_id")["label"].nunique().max() > 1:
        raise ValueError("A patient has conflicting labels")
    return table.reset_index(drop=True)


class EndoDataset(Dataset):
    def __init__(self, table, tokenizer, root=".", num_slices=8, image_size=224, max_length=128, augment=False):
        self.table = table.reset_index(drop=True)
        self.tokenizer, self.root = tokenizer, Path(root)
        self.num_slices, self.image_size, self.max_length = num_slices, image_size, max_length
        self.augment = augment

    def __len__(self):
        return len(self.table)

    def images(self, row):
        return load_series(self.root / row["series_path"], self.num_slices)

    def __getitem__(self, i):
        row = self.table.iloc[i]
        images = torch.stack([to_tensor(im, self.image_size) for im in self.images(row)])
        if self.augment:
            images = images * (1 + 0.1 * (torch.rand(1) - 0.5))  # mild intensity jitter
        text = self.tokenizer(str(row["symptoms"]), padding="max_length", truncation=True,
                              max_length=self.max_length, return_tensors="pt")
        return {
            "images": images,
            "input_ids": text["input_ids"][0],
            "attention_mask": text["attention_mask"][0],
            "label": torch.tensor(int(row["label"])),
        }
