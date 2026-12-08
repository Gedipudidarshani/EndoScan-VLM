# Model Card: EndoScan-VLM

> **Status: research prototype. No trained checkpoint is published and no diagnostic performance has been measured.**
> This card exists so that nobody mistakes the repository for a validated medical model.

## Model details
| | |
|---|---|
| Task | Binary classification from a pelvic MRI slice/series plus free-text symptoms: `Normal / Non-Endometriosis` vs `Endometriosis Detected` |
| Architecture | ResNet-34 image encoder (feature-map patch tokens) and DistilBERT text encoder (full token sequence), joined by two-way cross-attention, then a classifier head. See `backend/model.py` |
| Explainability | Grad-CAM heatmap returned with each prediction |
| Weights | **None distributed.** Without a checkpoint the API returns no prediction (`weights_loaded: false`) |
| Code licence | See `LICENSE` |
| Not implemented | ViT, BioClinicalBERT, hospital/PACS integration (the README architecture diagram says so) |

## Intended use
- Education and research on multimodal fusion, patient-level validation and explainability.
- A scaffold for a *clinician-supervised* study once ethically approved, labelled data exists.

## Out-of-scope use
- Any clinical use: diagnosis, triage, screening, treatment decisions.
- Use on populations, scanners or protocols other than those a future study validates.
- Use without a qualified clinician reviewing every output.

## Data
- **Training data: none labelled for endometriosis.** The only dataset referenced, PelvMRI, has no endometriosis labels or symptom records (see `docs/DATA.md`).
- Patient data is never committed to this repository.

## Metrics
| Metric | Value | 95% CI | Evidence |
|---|---|---|---|
| Accuracy / sensitivity / specificity / AUC-ROC | **not measured** | n/a | needs labelled patients; harness is `scripts/evaluate.py` |

Figures quoted in earlier versions of the project (92.5% accuracy, 93.8% sensitivity, 91.2% specificity, 95.47% accuracy)
came from synthetic or example data. **They are not results of this model and must not be cited as such.**

When real data exists, results are produced by `scripts/evaluate.py`: patient-level, test split only, patient-bootstrap
95% CIs, calibration (ECE, reliability bins) and a threshold table; it refuses to run if any patient appears in more
than one split. Cohorts with fewer than 20 patients in a class are flagged `underpowered`.

## Known failure modes and limitations
- **Untrained = uninformative.** A randomly initialised or proxy-trained network outputs arbitrary probabilities.
- **Small cohorts** give wide intervals; a point estimate on a few patients is not evidence.
- **Input screening is heuristic.** `is_valid_medical_scan` rejects colour photos but cannot certify that an image is a pelvic MRI of adequate quality.
- **Grad-CAM shows where the network looked, not why**, and can highlight non-pathological structures.
- **Distribution shift:** scanner, sequence, field strength, age and menstrual-phase variation are untested.
- **Ground truth for endometriosis** is often surgical/histological; imaging labels without it carry label noise.

## Ethical considerations
- Possible harms: false reassurance (missed disease) and false alarm; both matter in a condition already subject to diagnostic delay.
- Privacy: DICOM headers and free-text symptoms may identify people; de-identify before use (`docs/DATA.md`). The API does not log images or symptoms.
- Equity: no subgroup analysis exists; do not assume performance transfers across ages, ethnicities or care settings.
- A clinician must remain responsible for any decision.

## Paper
[FILL: paper title, venue, status (published / accepted / under review), DOI or link]. Not described as published in this repository until filled.
