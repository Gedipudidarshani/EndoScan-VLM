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
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        channels = self.backbone.feature_info.channels()[-1]
        self.projection = nn.Sequential(nn.Linear(channels, feature_dim), nn.ReLU(), nn.Dropout(0.2))

    def forward(self, images):
        feature_maps = self.backbone(images)[-1]
        return self.projection(self.global_pool(feature_maps).flatten(1)), feature_maps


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
        return self.projection(hidden[:, 0, :])


class MultimodalFusion(nn.Module):
    """Cross-attention between one pooled image vector and one pooled text vector."""

    def __init__(self, feature_dim=FEATURE_DIM, num_classes=NUM_CLASSES):
        super().__init__()
        self.cross_attention = nn.MultiheadAttention(feature_dim, num_heads=8, dropout=0.1)
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim * 2, feature_dim), nn.ReLU(), nn.BatchNorm1d(feature_dim), nn.Dropout(0.3),
            nn.Linear(feature_dim, feature_dim // 2), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(feature_dim // 2, num_classes))

    def forward(self, vision_features, text_features):
        v, t = vision_features.unsqueeze(0), text_features.unsqueeze(0)
        v_att, _ = self.cross_attention(v, t, t)
        t_att, _ = self.cross_attention(t, v, v)
        return self.classifier(torch.cat([v_att.squeeze(0), t_att.squeeze(0)], dim=1))


class EndoScanVLM(nn.Module):
    def __init__(self, feature_dim=FEATURE_DIM, num_classes=NUM_CLASSES, pretrained=False, text_config=None):
        super().__init__()
        self.vision_encoder = VisionEncoder(feature_dim=feature_dim, pretrained=pretrained)
        self.text_encoder = TextEncoder(feature_dim=feature_dim, pretrained=pretrained, config=text_config)
        self.fusion = MultimodalFusion(feature_dim, num_classes)

    def forward(self, images, input_ids, attention_mask):
        vision_features, feature_maps = self.vision_encoder(images)
        text_features = self.text_encoder(input_ids, attention_mask)
        return self.fusion(vision_features, text_features), vision_features, text_features, feature_maps


def adapt_state_dict(state):
    """Rename notebook-era `fusion.fusion_layers.*` keys to `fusion.classifier.*`."""
    return {k.replace("fusion.fusion_layers.", "fusion.classifier."): v for k, v in state.items()}


def load_vlm_model(model_path, device="cpu", **model_kwargs):
    """Return (model, weights_loaded). A present but incompatible checkpoint raises."""
    model = EndoScanVLM(**model_kwargs)
    loaded = False
    if model_path and Path(model_path).is_file():
        state = torch.load(model_path, map_location="cpu", weights_only=True)
        model.load_state_dict(adapt_state_dict(state))
        loaded = True
        logger.info("Loaded checkpoint %s", model_path)
    else:
        logger.warning("No checkpoint at %s. weights_loaded=false; predictions are disabled.", model_path)
    return model.to(device).eval(), loaded
