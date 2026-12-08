"""Convert PelvMRI DICOM to PNG and create or validate data/clinical_labels.csv.

    python scripts/prepare_dataset.py --zip "../archive (1).zip"
    python scripts/prepare_dataset.py --raw data/raw --labels my_labels.csv
"""
import argparse
import sys
import zipfile
from pathlib import Path

import pandas as pd
import pydicom

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.imaging import dicom_to_image  # noqa: E402

COLUMNS = ["patient_id", "series_id", "image_path", "symptoms", "label"]
PREFERRED = ("sag t2", "t2_blade", "ax t2")


def convert(raw: Path, out: Path) -> pd.DataFrame:
    rows = []
    for folder in sorted({p.parent for p in raw.rglob("*.dcm")}):
        parts = folder.relative_to(raw).parts
        patient = next((p for p in parts if p.lower().startswith("patient")), parts[0]).replace(" ", "_")
        series = folder.name.replace(" ", "_")
        target = out / "processed" / patient / series
        target.mkdir(parents=True, exist_ok=True)
        files = sorted(folder.glob("*.dcm"))
        headers = {f: pydicom.dcmread(f, stop_before_pixels=True) for f in files}
        files.sort(key=lambda f: (int(headers[f].get("InstanceNumber") or 0), f.name))
        for number, file in enumerate(files, 1):
            png = target / f"{number:04d}.png"
            if not png.exists():
                dicom_to_image(file).save(png)
        rows.append({"patient_id": patient, "series_id": series, "image_path": f"processed/{patient}/{series}",
                     "description": str(headers[files[0]].get("SeriesDescription", "")), "num_slices": len(files)})
        print(f"{patient}/{series}: {len(files)} slices")
    return pd.DataFrame(rows)


def make_template(index: pd.DataFrame) -> pd.DataFrame:
    """One preferred series per patient, with symptoms and label left blank."""
    rank = index["description"].str.lower().map(
        lambda d: next((i for i, key in enumerate(PREFERRED) if key in d), len(PREFERRED)))
    chosen = index.assign(rank=rank).sort_values(["patient_id", "rank", "series_id"]).groupby("patient_id").head(1)
    return chosen.assign(symptoms="", label="")[COLUMNS]


def validate(table: pd.DataFrame, base: Path, require_labels: bool = True) -> None:
    missing = [c for c in COLUMNS if c not in table.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    bad = [p for p in table["image_path"] if not (base / str(p)).exists()]
    if bad:
        raise ValueError(f"{len(bad)} image paths do not exist, for example {bad[0]}")
    if require_labels:
        if table[COLUMNS].isna().any().any():
            raise ValueError("Every row needs symptoms and a confirmed label")
        if not table["label"].isin([0, 1]).all():
            raise ValueError("label must be 0 or 1")
        if table.groupby("patient_id")["label"].nunique().max() > 1:
            raise ValueError("A patient has conflicting labels")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--zip", type=Path, help="dataset archive to extract")
    parser.add_argument("--raw", type=Path, help="extracted DICOM folder (default: <out>/raw)")
    parser.add_argument("--out", type=Path, default=Path("data"))
    parser.add_argument("--labels", type=Path, help="existing clinical label CSV")
    args = parser.parse_args()
    raw = args.raw or args.out / "raw"
    if args.zip:
        with zipfile.ZipFile(args.zip) as archive:
            archive.extractall(raw)
    index = convert(raw, args.out)
    if index.empty:
        raise SystemExit(f"No DICOM files under {raw}")
    index.to_csv(args.out / "series_index.csv", index=False)

    target = args.out / "clinical_labels.csv"
    if args.labels:
        table = pd.read_csv(args.labels)
        validate(table, args.out)
        table.to_csv(target, index=False)
        print(f"Validated labels written to {target}")
    elif target.exists():
        validate(pd.read_csv(target), args.out, require_labels=False)
        print(f"Kept existing {target}; paths are valid")
    else:
        make_template(index).to_csv(target, index=False)
        print(f"Wrote blank template {target}. A clinician must fill in symptoms and label.")


if __name__ == "__main__":
    main()
