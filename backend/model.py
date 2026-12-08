"""EndoScanVLM architecture, preprocessing and checkpoint loading."""
import logging
from pathlib import Path

import timm
import torch
import torchvision.transforms as transforms
from torch import nn
from transformers import AutoConfig, AutoModel

logger = logging.getLogger("endoscan.model")

FEATURE_DIM = 384
NUM_CLASSES = 2
MAX_LENGTH = 128
TEXT_MODEL = "distilbert-base-uncased"
CLASS_NAMES = ["Normal / Non-Endometriosis", "Endometriosis Detected"]

preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class VisionEncoder(nn.Module):
    def __init__(self, model_name="resnet34", feature_dim=FEATURE_DIM, pretrained=False):
        super().__init__()
        self.backbone = timm.create_model(model_name, pretrained=pretrained, features_only=True)
        channels = self.backbone.feature_info.channels()[-1]
        self.projection = nn.Sequential(nn.Linear(channels, feature_dim), nn.ReLU(), nn.Dropout(0.2))

    def forward(self, images):
        feature_maps = self.backbone(images)[-1]
        patches = feature_maps.flatten(2).transpose(1, 2)  # (batch, patches, channels)
        return self.projection(patches), feature_maps


class TextEncoder(nn.Module):
    def __init__(self, model_name=TEXT_MODEL, feature_dim=FEATURE_DIM, pretrained=False, config=None):
        super().__init__()
        if pretrained:
            self.bert = AutoModel.from_pretrained(model_name)
        else:
            self.bert = AutoModel.from_config(config or AutoConfig.from_pretrained(model_name))
        self.projection = nn.Sequential(
            nn.Linear(self.bert.config.hidden_size, feature_dim), nn.ReLU(), nn.Dropout(0.2))

    def forward(self, input_ids, attention_mask):
        hidden = self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return self.projection(hidden)


class MultimodalFusion(nn.Module):
    """Cross-attention in both directions between image patch tokens and text tokens."""

    FUSIONS = ("cross_attn", "concat")

    def __init__(self, feature_dim=FEATURE_DIM, num_classes=NUM_CLASSES, fusion="cross_attn"):
        super().__init__()
        if fusion not in self.FUSIONS:
            raise ValueError(f"fusion must be one of {self.FUSIONS}, got {fusion!r}")
        self.fusion = fusion
        # "concat" is the ablation baseline: masked-mean-pool each modality and concatenate. It exists so a
        # claim that cross-attention helps can be tested against it on the same data.
        if fusion == "cross_attn":
            self.token_attention = nn.MultiheadAttention(feature_dim, num_heads=8, dropout=0.1, batch_first=True)
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim * 2, feature_dim), nn.ReLU(), nn.BatchNorm1d(feature_dim), nn.Dropout(0.3),
            nn.Linear(feature_dim, feature_dim // 2), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(feature_dim // 2, num_classes))

    def forward(self, image_tokens, text_tokens, attention_mask):
        if self.fusion == "concat":
            mask = attention_mask.unsqueeze(-1).to(text_tokens.dtype)
            text_vector = (text_tokens * mask).sum(1) / mask.sum(1).clamp(min=1)
            return self.classifier(torch.cat([image_tokens.mean(1), text_vector], dim=1))
        padding = attention_mask == 0
        image_attended, _ = self.token_attention(image_tokens, text_tokens, text_tokens,
                                                 key_padding_mask=padding, need_weights=False)
        text_attended, _ = self.token_attention(text_tokens, image_tokens, image_tokens, need_weights=False)
        mask = attention_mask.unsqueeze(-1).to(text_tokens.dtype)
        image_vector = (image_tokens + image_attended).mean(1)
        text_vector = ((text_tokens + text_attended) * mask).sum(1) / mask.sum(1).clamp(min=1)
        return self.classifier(torch.cat([image_vector, text_vector], dim=1))


class EndoScanVLM(nn.Module):
    def __init__(self, feature_dim=FEATURE_DIM, num_classes=NUM_CLASSES, pretrained=False, text_config=None,
                 fusion="cross_attn"):
        super().__init__()
        self.vision_encoder = VisionEncoder(feature_dim=feature_dim, pretrained=pretrained)
        self.text_encoder = TextEncoder(feature_dim=feature_dim, pretrained=pretrained, config=text_config)
        self.fusion = MultimodalFusion(feature_dim, num_classes, fusion=fusion)

    def forward(self, images, input_ids, attention_mask):
        image_tokens, feature_maps = self.vision_encoder(images)
        text_tokens = self.text_encoder(input_ids, attention_mask)
        logits = self.fusion(image_tokens, text_tokens, attention_mask)
        return logits, image_tokens, text_tokens, feature_maps


def load_vlm_model(model_path, device="cpu", **model_kwargs):
    """Return (model, weights_loaded). Incompatible checkpoints, including pooled-fusion ones, raise."""
    model = EndoScanVLM(**model_kwargs)
    loaded = False
    if model_path and Path(model_path).is_file():
        state = torch.load(model_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        loaded = True
        logger.info("Loaded checkpoint %s", model_path)
    else:
        logger.warning("No checkpoint at %s. weights_loaded=false; predictions are disabled.", model_path)
    return model.to(device).eval(), loaded
