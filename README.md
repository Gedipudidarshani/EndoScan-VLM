<div align="center">

# 🔬 EndoScan-VLM

**Multimodal pelvic scan + symptom text pipeline for endometriosis research**

[![CI](https://github.com/Gedipudidarshani/EndoScan-VLM/actions/workflows/ci.yml/badge.svg)](https://github.com/Gedipudidarshani/EndoScan-VLM/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-ee4c2c)
![FastAPI](https://img.shields.io/badge/FastAPI-009688)
![License](https://img.shields.io/badge/license-MIT-green)
![Status](https://img.shields.io/badge/status-research%20prototype-orange)

[Quick start](#-quick-start) · [Architecture](#-architecture) · [Results](#-results) · [Training](#-training) · [API](#-api) · [Deployment](#-deployment)

</div>

> [!CAUTION]
> **Not a medical device.** No model here has been trained on labelled patient data, and **no diagnostic performance is claimed**. Do not use it for diagnosis or treatment.

> [!NOTE]
> Earlier accuracy figures for this project (92.5%, 95.47%) came from synthetic data or example values. They do not measure the ability to detect endometriosis in patients. The earlier script is kept in `legacy/`.

## ✨ Features

- **DICOM pipeline:** converts pelvic MRI series to normalised PNG and builds a label template
- **Multimodal model:** ResNet-34 image patches and DistilBERT text tokens joined by two-way cross-attention (`--fusion concat` trains the pooled ablation baseline, so the benefit of attention can be tested rather than assumed)
- **Leakage-safe training:** patient-level train/validation/test split with class weighting
- **FastAPI service:** health check, input screening, upload limits and Grad-CAM
- **Streamlit UI:** scan preview, symptom entry, heatmap and downloadable JSON report
- **Safe by default:** without a trained checkpoint, no prediction is returned
- **Ready to ship:** Docker Compose, Render blueprint and GitHub Actions CI

## 🚀 Quick start

```bash
git clone https://github.com/Gedipudidarshani/EndoScan-VLM.git
cd EndoScan-VLM
docker compose up --build
```

UI: <http://localhost:8501> · API docs: <http://localhost:8000/docs>

<details>
<summary>Run without Docker</summary>

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements-dev.txt
uvicorn backend.app:app --port 8000      # terminal 1
streamlit run frontend/ui.py             # terminal 2
```

</details>

## 🧠 Architecture

```mermaid
flowchart LR
    A[Scan: PNG, JPG or DICOM] --> S[Input screening] --> V[ResNet-34]
    T[Symptom text] --> B[DistilBERT]
    V --> F[Cross-attention fusion]
    B --> F
    F --> C[Classifier]
    C --> O[Class probabilities]
    C --> G[Grad-CAM overlay]
```

<details>
<summary>Original conceptual design (not all of it is implemented)</summary>

![Conceptual design](assets/architecture.jpg)

ViT, BioClinicalBERT and the hospital integration interface in this diagram are not implemented.

</details>

## 🖼️ Screenshots

Captured from the running app with **no trained checkpoint** and a synthetic gradient image as input, which is the honest state of this repository. The API refuses to guess.

| Streamlit UI | API docs |
|---|---|
| ![UI with no checkpoint](docs/img/ui-no-checkpoint.png) | ![API docs](docs/img/api-docs.png) |
| Scan and symptoms accepted; **"No trained checkpoint is mounted, so no prediction is made."** | `/health`, `/model-info` (weights hash, training-data statement) and `/predict` |

## 📊 Results

These are **engineering results**. They show the pipeline works, not that it can detect disease.

### Dataset processing

![MRI slices by sequence type](assets/dataset_overview.png)

| Measure | Value |
|---|---|
| Patients / series / slices | 5 / 109 / 7,074 |
| Slices converted from DICOM | 7,074 (100%) |
| Real slices accepted by the input screen | 7,038 (99.5%) |
| Real slices wrongly rejected | 36 (0.5%) |

### Model and speed

| Measure | Value |
|---|---|
| Parameters | 89.1 million |
| Inference with Grad-CAM, median of 20 slices | under 1 s (laptop CPU, 10 threads; varies with load) |

Reproduce with `python scripts/benchmark.py --data data`.

### Diagnostic accuracy

> [!IMPORTANT]
> The "originally reported" values below are **not patient results**. They are listed for traceability. The code in this repository does not reproduce them. Do not cite them as evidence that this model detects endometriosis.

| Metric | Originally reported | Measured on labelled patients |
|---|:-:|:-:|
| Accuracy | 92.5% | not measured |
| Sensitivity | 93.8% | not measured |
| Specificity | 91.2% | not measured |
| AUC-ROC | 0.94 | not measured |

The original values are those in the project paper. An earlier version of this README also gave 95.47% accuracy.

<details>
<summary>Originally reported class-wise values (same caveat)</summary>

| Class | Precision | Recall | F1 |
|---|:-:|:-:|:-:|
| Normal | 0.98 | 0.99 | 0.99 |
| Mild | 0.92 | 0.90 | 0.91 |
| Moderate | 0.89 | 0.87 | 0.88 |
| Severe | 0.94 | 0.92 | 0.93 |

The current model is binary and does not grade severity.

</details>

The available dataset has no endometriosis labels or symptom records, so performance on patients cannot be measured yet.

**How results will be produced (and how they cannot be inflated).** Once labelled patients exist,
`python scripts/evaluate.py --predictions preds.csv --out results/metrics.json --plot` scores the **test patients only**,
aggregates slices to patients, reports patient-bootstrap 95% CIs, calibration (ECE, reliability bins) and a threshold
table, flags cohorts under 20 patients per class as `underpowered`, and **refuses to run if any patient appears in more
than one split**. See [`MODEL_CARD.md`](MODEL_CARD.md) and [`docs/DATA.md`](docs/DATA.md).

## 🗂 Dataset

[PelvMRI](https://www.kaggle.com/datasets/medaidatahub/pelvmri-pelvic-mri-dataset). Check its licence before use. No patient data is committed to this repository.

```bash
python scripts/prepare_dataset.py --zip path/to/archive.zip
```

This writes `data/processed/<patient>/<series>/*.png` and `data/clinical_labels.csv`:

| Column | Meaning |
|---|---|
| `patient_id` | Pseudonymous ID, used to keep splits separate |
| `series_id` | MRI series |
| `image_path` | Image or series folder, relative to the CSV |
| `symptoms` | Free text without identifiers |
| `label` | 1 = confirmed endometriosis, 0 = ruled out |

A clinician must supply `symptoms` and `label`.

## 🏋 Training

```bash
python scripts/train_vlm.py --csv data/clinical_labels.csv       # multimodal model
python scripts/train_cnn.py --csv data/clinical_labels.csv       # image-only baseline
python scripts/predict_image.py scan.png --symptoms "pelvic pain"
python scripts/batch_inference.py --csv data/clinical_labels.csv
```

Patients are split 60/20/20. The checkpoint is chosen by validation AUC and test patients are scored once. Training refuses fewer than 20 patients per class; credible clinical evidence needs far more, plus external validation.

## 🔌 API

| Endpoint | Purpose |
|---|---|
| `GET /health` | `status`, `device`, `weights_loaded`, `model_path` |
| `POST /predict` | `file` (scan) and `symptoms` (text) |
| `GET /model-info` | model description, `weights_loaded`, SHA-256 of the mounted weights, training-data statement, disclaimer |

Set `ENDOSCAN_API_KEY` to require an `X-API-Key` header on `/predict` and `/model-info` (401 otherwise); `RATE_LIMIT_PER_MIN` (default 30) returns 429 when exceeded. `/health` stays open.

```bash
curl http://localhost:8000/health
curl -F "file=@scan.png" -F "symptoms=pelvic pain, dysmenorrhea" http://localhost:8000/predict
```

Errors: `400` empty, undecodable or non-scan input; `413` file too large; `422` missing fields. The input screen is a colour and edge heuristic and cannot confirm pelvic anatomy.

Configuration is listed in `.env.example`. Put a trained checkpoint at `models/endoscan_best_model.pth`.

## ☁ Deployment

> [!WARNING]
> The API has no authentication or rate limiting. Do not expose it publicly with real patient data.

| Target | Steps |
|---|---|
| Render | Create a Blueprint from `render.yaml`; set `API_URL` and `CORS_ORIGINS`. Supply the checkpoint through a disk and `MODEL_PATH`. |
| Hugging Face Spaces | One Docker Space per service. Copy the matching file from `docker/` to `Dockerfile`; set `app_port` to 8000 or 8501. |
| Streamlit Community Cloud | Deploy `frontend/ui.py`; set `API_URL` in secrets to a hosted backend. |

## 📁 Project layout

```
backend/    FastAPI service, model, Grad-CAM
frontend/   Streamlit UI
scripts/    dataset preparation, training, inference, benchmark, evaluation (evaluate.py, evaluation.py)
docs/       DATA.md (data requirements, why PelvMRI cannot support diagnostic claims)
results/    committed metrics (empty until labelled patients exist)
tests/      API and pipeline tests
docker/     backend and frontend images
assets/     diagrams and figures
legacy/     earlier synthetic-data script
```

## 🧪 Tests

```bash
ruff check .
pytest -v tests/
```

## 🗺 Roadmap

- [ ] Ethics-approved, labelled multimodal cohort
- [ ] Patient-level evaluation with confidence intervals
- [ ] External validation on a second site
- [ ] Probability calibration
- [ ] Authentication for the API

## 📄 Licence

[MIT](LICENSE)
