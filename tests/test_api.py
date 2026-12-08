import base64
import io

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image
from transformers import DistilBertConfig

from backend.app import create_app
from backend.model import EndoScanVLM, load_vlm_model

TINY = DistilBertConfig(vocab_size=100, dim=32, n_layers=1, n_heads=4, hidden_dim=64)


def tokenizer(_text, max_length, **_):
    return {"input_ids": torch.ones(1, max_length, dtype=torch.long),
            "attention_mask": torch.ones(1, max_length, dtype=torch.long)}


@pytest.fixture(scope="module")
def model():
    return EndoScanVLM(text_config=TINY).eval()


def client(model, loaded):
    return TestClient(create_app(model, tokenizer, weights_loaded=loaded))


def png(array):
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return buffer.getvalue()


SCAN = png(np.tile(np.linspace(0, 200, 128, dtype=np.uint8), (128, 1)))
PHOTO = png(np.full((64, 64, 3), (255, 0, 0), dtype=np.uint8))


def post(api, data=SCAN, symptoms="pelvic pain", name="scan.png"):
    return api.post("/predict", files={"file": (name, data)}, data={"symptoms": symptoms})


def test_health(model):
    body = client(model, False).get("/health").json()
    assert body["status"] == "ok" and body["weights_loaded"] is False
    assert {"device", "model_path"} <= body.keys()


def test_predict_with_weights(model):
    response = post(client(model, True))
    assert response.status_code == 200
    body = response.json()
    assert abs(sum(body["probabilities"].values()) - 1) < 1e-5
    assert Image.open(io.BytesIO(base64.b64decode(body["gradcam_heatmap"]))).size == (128, 128)


def test_untrained_model_gives_no_prediction(model):
    response = post(client(model, False))
    assert response.status_code == 200
    assert response.json()["prediction"] is None


def test_rejects_colour_photo(model):
    assert post(client(model, True), PHOTO).status_code == 400


@pytest.mark.parametrize("kwargs", [{"symptoms": "   "}, {"data": b"not an image"}, {"data": b""}])
def test_rejects_bad_input(model, kwargs):
    assert post(client(model, True), **kwargs).status_code in (400, 422)


def test_missing_fields(model):
    assert client(model, True).post("/predict").status_code == 422


def test_upload_limit(model, monkeypatch):
    monkeypatch.setenv("MAX_UPLOAD_MB", "0.0001")
    assert post(client(model, True)).status_code == 413


def test_notebook_checkpoint_keys_load(model, tmp_path):
    state = {k.replace("fusion.classifier.", "fusion.fusion_layers."): v for k, v in model.state_dict().items()}
    torch.save(state, tmp_path / "old.pth")
    loaded, ok = load_vlm_model(tmp_path / "old.pth", text_config=TINY)
    assert ok
    assert torch.equal(loaded.fusion.classifier[0].weight, model.fusion.classifier[0].weight)
