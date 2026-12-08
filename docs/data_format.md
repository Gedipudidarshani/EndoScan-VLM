# Labels file

CSV with one row per patient series.

| Column | Meaning |
|---|---|
| patient_id | Pseudonymous ID, used to group cross-validation folds |
| series_path | Series folder, relative to `--root` |
| symptoms | Free text without names or identifiers |
| label | 1 = endometriosis confirmed, 0 = ruled out |

Record how each label was established (surgery/histology or expert imaging read). Do not guess or generate labels.
