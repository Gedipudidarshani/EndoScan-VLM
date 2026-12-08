# Data requirements

## What a valid study needs
| Requirement | Detail |
|---|---|
| Ethics | Institutional review / ethics approval and a data-use agreement covering secondary use of imaging and symptoms |
| De-identification | Strip DICOM tags that identify people (name, ID, DOB, dates, institution); use a pseudonymous `patient_id`; review free text for identifiers |
| Labels | `label` = 1 for **confirmed** endometriosis, 0 for ruled out, assigned by a clinician from an agreed reference standard (e.g. surgical/histological or expert consensus). Document the standard |
| Size | Training refuses fewer than 20 patients per class. That is a floor for running, **not** a sufficient sample for clinical claims |
| Splits | Patient-level only. Never split by slice or series. Prefer an external site as the final test set |

## CSV schema (`data/clinical_labels.csv`)
| Column | Meaning |
|---|---|
| `patient_id` | Pseudonymous ID; used to keep splits disjoint |
| `series_id` | MRI series |
| `image_path` | Image or series folder, relative to the CSV |
| `symptoms` | Free text, no identifiers |
| `label` | 1 = confirmed endometriosis, 0 = ruled out |

## Why PelvMRI alone cannot support diagnostic claims
The public PelvMRI dataset has **no endometriosis labels and no symptom records** (README). Training on it would require
inventing labels, which is exactly how earlier, unsupported accuracy figures arose. It is useful for exercising the DICOM
pipeline (`scripts/prepare_dataset.py`) and the API, nothing more. [FILL: confirm the patient count of the copy you hold.]

## Pipeline check without real labels
`tests/` build tiny synthetic checkpoints and arrays to test code paths. Those are software tests; they say nothing about
clinical performance and are never written to `results/`.

## Producing results once data exists
```bash
python scripts/train_vlm.py --csv data/clinical_labels.csv
# export per-slice probabilities with columns patient_id,label,prob,split, then:
python scripts/evaluate.py --predictions preds.csv --out results/metrics.json --plot
```
`evaluate.py` scores the test split only, aggregates to patients, reports patient-bootstrap CIs and calibration, and exits
with an error if any patient appears in more than one split.

## Proxy experiment (not implemented)
A pipeline demonstration on a *public labelled* medical-imaging dataset was considered. It is not included because it
needs a dataset you have rights to use. If added, its outputs must be saved as `results/proxy_metrics.json` and labelled
"proxy task, NOT endometriosis" everywhere. [FILL: which dataset you can legally use.]
