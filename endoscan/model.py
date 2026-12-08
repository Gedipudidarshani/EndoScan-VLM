"""ViT + clinical text encoder with cross-attention fusion (paper equations 1-6)."""
from dataclasses import asdict, dataclass

import timm
import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoConfig, AutoModel, BertConfig, BertModel


@dataclass
class Config:
    vision_model: str = "vit_small_patch16_224"
    text_model: str = "emilyalsentzer/Bio_ClinicalBERT"  # "tiny" = offline test encoder
    dim: int = 256
    heads: int = 8
    image_size: int = 224
    num_slices: int = 8
    max_length: int = 128
    freeze_encoders: bool = True

    def to_dict(self):
        return asdict(self)


TINY_VOCAB = 30522


class EndoScanVLM(nn.Module):
    def __init__(self, config: Config, pretrained: bool = True):
        super().__init__()
        self.config = config
        self.vision = timm.create_model(config.vision_model, pretrained=pretrained,
                                        num_classes=0, img_size=config.image_size)
        if config.text_model == "tiny":
            self.text = BertModel(BertConfig(vocab_size=TINY_VOCAB, hidden_size=64, num_hidden_layers=1,
                                             num_attention_heads=4, intermediate_size=128))
        elif pretrained:
            self.text = AutoModel.from_pretrained(config.text_model)
        else:
            self.text = AutoModel.from_config(AutoConfig.from_pretrained(config.text_model))
        if config.freeze_encoders:
            for encoder in (self.vision, self.text):
                encoder.requires_grad_(False)
        self.image_proj = nn.Linear(self.vision.num_features, config.dim)
        self.text_proj = nn.Linear(self.text.config.hidden_size, config.dim)
        self.cross = nn.MultiheadAttention(config.dim, config.heads, dropout=0.1, batch_first=True)
        self.gate = nn.Parameter(torch.zeros(1))  # sigmoid(gate) = lambda in equation 1
        self.head = nn.Sequential(nn.LayerNorm(config.dim), nn.Dropout(0.3), nn.Linear(config.dim, 2))

    def train(self, mode: bool = True):
        super().train(mode)
        if self.config.freeze_encoders:
            self.vision.eval()
            self.text.eval()
        return self

    def forward(self, images, input_ids, attention_mask):
        batch, slices = images.shape[:2]
        tokens = self.vision.forward_features(images.flatten(0, 1))
        tokens = tokens[:, self.vision.num_prefix_tokens:]          # patch tokens only
        patches = tokens.shape[1]
        image_tokens = self.image_proj(tokens).reshape(batch, slices * patches, -1)
        hidden = self.text(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        text_tokens = self.text_proj(hidden)

        # Image queries attend to text keys/values (equation 2).
        attended, _ = self.cross(image_tokens, text_tokens, text_tokens,
                                 key_padding_mask=attention_mask == 0, need_weights=False)
        mask = attention_mask.unsqueeze(-1).float()
        z_text = (text_tokens * mask).sum(1) / mask.sum(1)
        z_image = (image_tokens + attended).mean(1)
        lam = torch.sigmoid(self.gate)
        logits = self.head(lam * z_image + (1 - lam) * z_text)
        return {"logits": logits, "z_image": image_tokens.mean(1), "z_text": z_text,
                "image_tokens": image_tokens, "patches": patches}


def loss_fn(output, labels, class_weights=None, contrastive_weight=0.1, temperature=0.07):
    """Cross-entropy plus symmetric image-text contrastive loss (equations 4-5)."""
    loss = F.cross_entropy(output["logits"], labels, weight=class_weights)
    if len(labels) > 1 and contrastive_weight:
        sim = F.normalize(output["z_image"], dim=1) @ F.normalize(output["z_text"], dim=1).T / temperature
        target = torch.arange(len(labels), device=labels.device)
        loss = loss + contrastive_weight * (F.cross_entropy(sim, target) + F.cross_entropy(sim.T, target)) / 2
    return loss
