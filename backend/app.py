"""FastAPI inference service: uvicorn backend.app:app"""
import hashlib
import hmac
import io
import logging
import os
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager

import torch
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from transformers import AutoTokenizer

from .explainability import generate_gradcam, is_valid_medical_scan
from .imaging import dicom_to_image
from .model import CLASS_NAMES, MAX_LENGTH, TEXT_MODEL, load_vlm_model, preprocess

DISCLAIMER = "Research prototype. Not a medical device. Not for diagnosis or treatment decisions."

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO").upper(),
                    format="%(asctime)s level=%(levelname)s logger=%(name)s %(message)s")
logger = logging.getLogger("endoscan.api")


def _sha256(path: str):
    try:
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


class RateLimiter:
    """Sliding-window limiter per client address (in-memory, per process)."""

    def __init__(self, per_minute: int):
        self.per_minute, self.hits, self.lock = per_minute, defaultdict(deque), threading.Lock()

    def check(self, client: str) -> bool:
        if self.per_minute <= 0:
            return True
        now = time.monotonic()
        with self.lock:
            window = self.hits[client]
            while window and now - window[0] > 60:
                window.popleft()
            if len(window) >= self.per_minute:
                return False
            window.append(now)
            return True


def create_app(model=None, tokenizer=None, weights_loaded=False) -> FastAPI:
    """Pass a model and tokenizer to skip loading (used by tests)."""
    model_path = os.getenv("MODEL_PATH", "models/endoscan_best_model.pth")
    max_bytes = int(float(os.getenv("MAX_UPLOAD_MB", "10")) * 1024 * 1024)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    state = {"model": model, "tokenizer": tokenizer, "weights_loaded": weights_loaded, "weights_sha256": None}
    api_key = os.getenv("ENDOSCAN_API_KEY", "")           # empty = auth disabled (local development)
    limiter = RateLimiter(int(os.getenv("RATE_LIMIT_PER_MIN", "30")))

    def guard(request: Request):
        """Optional API-key check, then a per-client rate limit. Applied to every non-health endpoint."""
        if api_key:
            supplied = request.headers.get("x-api-key", "")
            if not hmac.compare_digest(supplied.encode(), api_key.encode()):
                raise HTTPException(401, "Missing or invalid API key.")
        if not limiter.check(request.client.host if request.client else "unknown"):
            raise HTTPException(429, "Rate limit exceeded. Try again shortly.")

    @asynccontextmanager
    async def lifespan(_app):
        if state["model"] is None:
            fusion = os.getenv("FUSION", "cross_attn")
            state["model"], state["weights_loaded"] = load_vlm_model(model_path, device, fusion=fusion)
            state["tokenizer"] = AutoTokenizer.from_pretrained(TEXT_MODEL)
        yield

    app = FastAPI(title="EndoScan-VLM API", description=DISCLAIMER, lifespan=lifespan)
    origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:8501").split(",") if o.strip()]
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"], allow_headers=["*"])

    @app.get("/health")
    def health():
        return {"status": "ok", "device": device, "weights_loaded": state["weights_loaded"],
                "model_path": model_path}

    @app.get("/model-info", dependencies=[Depends(guard)])
    def model_info():
        if state["weights_loaded"] and state["weights_sha256"] is None:
            state["weights_sha256"] = _sha256(model_path)
        return {
            "model": "EndoScanVLM (ResNet-34 patch tokens x DistilBERT tokens, two-way cross-attention)",
            "weights_loaded": state["weights_loaded"],
            "weights_sha256": state["weights_sha256"] if state["weights_loaded"] else None,
            "training_data": "None documented. No labelled endometriosis dataset exists for this project; "
                             "no diagnostic performance has been measured (see MODEL_CARD.md).",
            "disclaimer": DISCLAIMER,
        }

    @app.post("/predict", dependencies=[Depends(guard)])
    def predict(file: UploadFile = File(...), symptoms: str = Form(...)):
        if not symptoms.strip():
            raise HTTPException(400, "Symptoms must not be empty.")
        contents = file.file.read(max_bytes + 1)
        if not contents:
            raise HTTPException(400, "The uploaded file is empty.")
        if len(contents) > max_bytes:
            raise HTTPException(413, "The uploaded file is too large.")
        try:
            if (file.filename or "").lower().endswith(".dcm"):
                image = dicom_to_image(io.BytesIO(contents)).convert("RGB")
            else:
                image = Image.open(io.BytesIO(contents)).convert("RGB")
        except Exception as error:
            raise HTTPException(400, "The file could not be decoded as an image.") from error
        if not is_valid_medical_scan(image):
            raise HTTPException(400, "This looks like a photo or document. Upload a grayscale MRI or ultrasound scan.")

        result = {"weights_loaded": state["weights_loaded"], "prediction": None, "confidence": None,
                  "probabilities": None, "gradcam_heatmap": None, "disclaimer": DISCLAIMER}
        if not state["weights_loaded"]:
            result["message"] = "No trained checkpoint is mounted, so no prediction is made."
            return result
        try:
            tensor = preprocess(image).unsqueeze(0).to(device)
            text = state["tokenizer"](symptoms, max_length=MAX_LENGTH, padding="max_length",
                                      truncation=True, return_tensors="pt")
            probs, heatmap = generate_gradcam(state["model"], tensor, text["input_ids"].to(device),
                                              text["attention_mask"].to(device), image)
        except Exception as error:
            logger.exception("inference_failed")
            raise HTTPException(500, "Inference failed. See server logs.") from error
        top = max(range(len(probs)), key=probs.__getitem__)
        logger.info("prediction_made class=%d", top)  # symptoms and images are never logged
        result.update(prediction=CLASS_NAMES[top], confidence=probs[top],
                      probabilities={"Normal": probs[0], "Endometriosis": probs[1]}, gradcam_heatmap=heatmap)
        return result

    return app


app = create_app()
