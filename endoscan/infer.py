"""Load a trained checkpoint and predict with a gradient-based relevance map."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .data import to_tensor
from .model import Config, EndoScanVLM
from .tokenizer import get_tokenizer


class Predictor:
    def __init__(self, checkpoint):
        if not Path(checkpoint).is_file():
            raise FileNotFoundError(f"No trained checkpoint at {checkpoint}. Untrained models are never served.")
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.config = Config(**saved["config"])
        self.synthetic = saved["synthetic"]
        self.model = EndoScanVLM(self.config, pretrained=False)
        self.model.load_state_dict(saved["state_dict"])
        self.model.eval()
        self.tokenizer = get_tokenizer(self.config.text_model)

    def predict(self, images, symptoms: str):
        """images: list of PIL slices. Returns (probability, per-slice RGB overlays)."""
        size = self.config.image_size
        batch = torch.stack([to_tensor(im, size) for im in images])[None]
        text = self.tokenizer(symptoms, padding="max_length", truncation=True,
                              max_length=self.config.max_length, return_tensors="pt")
        captured = {}
        hook = self.model.image_proj.register_forward_hook(
            lambda _m, _i, out: captured.update(tokens=out.requires_grad_(True) if not out.requires_grad else out))
        try:
            output = self.model(batch, text["input_ids"], text["attention_mask"])
        finally:
            hook.remove()
        probability = output["logits"].softmax(1)[0, 1]
        gradient, = torch.autograd.grad(output["logits"][0, 1], captured["tokens"])
        relevance = (gradient * captured["tokens"]).sum(-1).clamp(min=0).detach()
        relevance = relevance / relevance.max().clamp(min=1e-8)
        grid = int(round(output["patches"] ** 0.5))
        overlays = []
        for i in range(len(images)):
            heat = Image.fromarray((relevance[i].reshape(grid, grid).numpy() * 255).astype(np.uint8))
            heat = np.asarray(heat.resize((size, size), Image.BILINEAR), dtype=np.float32)[..., None] / 255
            base = ((batch[0, i].permute(1, 2, 0).numpy() + 1) * 127.5)
            red = np.array([255, 40, 0], dtype=np.float32)
            overlays.append((base * (1 - 0.5 * heat) + red * 0.5 * heat).astype(np.uint8))
        return float(probability.detach()), overlays
