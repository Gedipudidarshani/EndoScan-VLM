import base64
import io

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image
from transformers import DistilBertConfig

from backend.app import create_app
from backend.explainability import generate_gradcam
from backend.model import EndoScanVLM, MultimodalFusion, load_vlm_model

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


def test_checkpoint_round_trip_full_size(tmp_path):
    saved = EndoScanVLM(text_config=DistilBertConfig())
    torch.save(saved.state_dict(), tmp_path / "full.pth")
    loaded, ok = load_vlm_model(tmp_path / "full.pth", text_config=DistilBertConfig())
    assert ok
    assert torch.equal(loaded.fusion.classifier[0].weight, saved.fusion.classifier[0].weight)


def test_pooled_fusion_checkpoint_is_rejected(model, tmp_path):
    state = {k.replace("token_attention", "cross_attention"): v for k, v in model.state_dict().items()}
    torch.save(state, tmp_path / "old.pth")
    with pytest.raises(RuntimeError):
        load_vlm_model(tmp_path / "old.pth", text_config=TINY)


def test_attention_is_over_token_sequences():
    torch.manual_seed(0)
    fusion = MultimodalFusion().eval()
    image, text = torch.randn(1, 49, 384), torch.randn(1, 6, 384)
    mask = torch.tensor([[1, 1, 1, 1, 0, 0]])
    _, weights = fusion.token_attention(image, text, text, key_padding_mask=mask == 0)
    assert weights.shape == (1, 49, 6)
    assert weights[..., 4:].abs().max() == 0  # padding gets no attention
    assert weights[..., :4].std() > 0  # not a constant 1 as with a single key
    padded_changed = text.clone()
    padded_changed[:, 4:] = 100
    base = fusion(image, text, mask)
    assert torch.allclose(base, fusion(image, padded_changed, mask), atol=1e-5)
    assert not torch.allclose(base, fusion(torch.randn_like(image), text, mask))


def test_gradcam_changes_the_overlay(model):
    torch.manual_seed(0)
    image = Image.new("RGB", (96, 64), (90, 90, 90))
    ids = torch.ones(1, 8, dtype=torch.long)
    probs, encoded = generate_gradcam(model, torch.randn(1, 3, 224, 224), ids, ids, image)
    overlay = np.array(Image.open(io.BytesIO(base64.b64decode(encoded))))
    assert overlay.shape == (64, 96, 3) and abs(sum(probs) - 1) < 1e-5
    assert overlay.std() > 0 and all(p.grad is None for p in model.parameters())


# ---------------------------------------------------------------- auth, rate limit, model-info
def test_api_key_is_enforced_when_configured(model, monkeypatch):
    monkeypatch.setenv("ENDOSCAN_API_KEY", "s3cret")
    api = client(model, True)
    assert post(api).status_code == 401
    assert api.get("/model-info").status_code == 401
    ok = api.post("/predict", files={"file": ("scan.png", SCAN)}, data={"symptoms": "pelvic pain"},
                  headers={"X-API-Key": "s3cret"})
    assert ok.status_code == 200
    assert api.get("/health").status_code == 200            # health stays open for orchestrators


def test_wrong_api_key_is_rejected(model, monkeypatch):
    monkeypatch.setenv("ENDOSCAN_API_KEY", "s3cret")
    api = client(model, True)
    assert api.get("/model-info", headers={"X-API-Key": "wrong"}).status_code == 401


def test_rate_limit_returns_429(model, monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_PER_MIN", "3")
    api = client(model, False)
    codes = [api.get("/model-info").status_code for _ in range(5)]
    assert codes[:3] == [200, 200, 200] and codes[3:] == [429, 429]


def test_model_info_without_weights_makes_no_performance_claim(model):
    body = client(model, False).get("/model-info").json()
    assert body["weights_loaded"] is False and body["weights_sha256"] is None
    assert "not" in body["disclaimer"].lower() and "no diagnostic performance" in body["training_data"].lower()


def test_model_info_reports_the_weights_hash(model, tmp_path, monkeypatch):
    import hashlib
    weights = tmp_path / "w.pth"
    weights.write_bytes(b"fake-weights")
    monkeypatch.setenv("MODEL_PATH", str(weights))
    body = client(model, True).get("/model-info").json()
    assert body["weights_sha256"] == hashlib.sha256(b"fake-weights").hexdigest()


# ---------------------------------------------------------------- fusion ablation
def test_concat_ablation_has_the_same_interface_but_no_attention():
    concat = MultimodalFusion(fusion="concat").eval()
    assert not hasattr(concat, "token_attention")
    out = concat(torch.randn(2, 49, 384), torch.randn(2, 6, 384), torch.ones(2, 6, dtype=torch.long))
    assert out.shape == (2, 2)


@pytest.mark.parametrize("fusion", ["cross_attn", "concat"])
def test_padding_tokens_never_change_the_output(fusion):
    torch.manual_seed(1)
    layer = MultimodalFusion(fusion=fusion).eval()
    image, text = torch.randn(1, 49, 384), torch.randn(1, 6, 384)
    mask = torch.tensor([[1, 1, 1, 0, 0, 0]])
    noisy = text.clone()
    noisy[:, 3:] = 50
    assert torch.allclose(layer(image, text, mask), layer(image, noisy, mask), atol=1e-5)


def test_unknown_fusion_is_rejected():
    with pytest.raises(ValueError, match="fusion must be one of"):
        MultimodalFusion(fusion="average")


def test_checkpoint_from_the_other_fusion_is_rejected(tmp_path):
    path = tmp_path / "concat.pth"
    torch.save(EndoScanVLM(text_config=TINY, fusion="concat").state_dict(), path)
    with pytest.raises(RuntimeError):
        load_vlm_model(str(path), text_config=TINY)                       # default cross_attn
    model, loaded = load_vlm_model(str(path), text_config=TINY, fusion="concat")
    assert loaded is True


def test_both_fusions_train_a_step_and_reach_both_encoders():
    for fusion in ("cross_attn", "concat"):
        m = EndoScanVLM(text_config=TINY, fusion=fusion)
        ids = torch.ones(2, 8, dtype=torch.long)
        logits, *_ = m(torch.randn(2, 3, 224, 224), ids, ids)
        logits.sum().backward()
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.vision_encoder.parameters()), fusion
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.text_encoder.parameters()), fusion
