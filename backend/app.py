"""FastAPI inference service: uvicorn backend.app:app"""
import io
import logging
import os
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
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


def create_app(model=None, tokenizer=None, weights_loaded=False) -> FastAPI:
    """Pass a model and tokenizer to skip loading (used by tests)."""
    model_path = os.getenv("MODEL_PATH", "models/endoscan_best_model.pth")
    max_bytes = int(float(os.getenv("MAX_UPLOAD_MB", "10")) * 1024 * 1024)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    state = {"model": model, "tokenizer": tokenizer, "weights_loaded": weights_loaded}

    @asynccontextmanager
    async def lifespan(_app):
        if state["model"] is None:
            state["model"], state["weights_loaded"] = load_vlm_model(model_path, device)
            state["tokenizer"] = AutoTokenizer.from_pretrained(TEXT_MODEL)
        yield

    app = FastAPI(title="EndoScan-VLM API", description=DISCLAIMER, lifespan=lifespan)
    origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:8501").split(",") if o.strip()]
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"], allow_headers=["*"])

    @app.get("/health")
    def health():
        return {"status": "ok", "device": device, "weights_loaded": state["weights_loaded"],
                "model_path": model_path}

    @app.post("/predict")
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
