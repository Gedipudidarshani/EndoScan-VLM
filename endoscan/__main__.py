"""Index a DICOM folder: python -m endoscan DATA_DIR"""
import argparse

from .data import index_dataset, pick_series

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("root")
parser.add_argument("--template", default="labels_template.csv")
args = parser.parse_args()

index = index_dataset(args.root)
if index.empty:
    raise SystemExit(f"No DICOM files under {args.root}")
chosen = pick_series(index)
print(f"{index['patient_id'].nunique()} patients, {len(index)} series, {index['num_slices'].sum()} slices")
print(chosen[["patient_id", "description", "num_slices"]].to_string(index=False))
chosen.assign(symptoms="", label="")[["patient_id", "series_path", "symptoms", "label"]].to_csv(args.template, index=False)
print(f"Wrote {args.template}. A clinician must fill in symptoms and label (0/1).")
