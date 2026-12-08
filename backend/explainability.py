"""Input screening and Grad-CAM."""
import base64
import io

import cv2
import numpy as np
import torch
from PIL import Image


def is_valid_medical_scan(image: Image.Image) -> bool:
    """Heuristic that rejects colourful photos and dense text pages. It cannot verify anatomy."""
    rgb = np.array(image.convert("RGB"))
    saturation = np.mean(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[:, :, 1])
    edges = cv2.Canny(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), 100, 200)
    return bool(np.mean(edges > 0) <= 0.25 and saturation <= 85)


def generate_gradcam(model, image_tensor, input_ids, attention_mask, raw_image):
    """Run the model once; return (probabilities, base64 JPEG Grad-CAM overlay of the top class)."""
    model.eval()
    with torch.enable_grad():
        logits, _, _, feature_maps = model(image_tensor, input_ids, attention_mask)
        top = int(logits.argmax(1))
        gradients, = torch.autograd.grad(logits[0, top], feature_maps)
    weights = gradients.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * feature_maps).sum(1))[0].detach().cpu().numpy()
    if cam.max() > 0:
        cam = cam / cam.max()

    original = np.array(raw_image.convert("RGB"))
    cam = cv2.resize(cam, (original.shape[1], original.shape[0]))
    heatmap = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(original, 0.6, heatmap, 0.4, 0)
    buffer = io.BytesIO()
    Image.fromarray(overlay).save(buffer, format="JPEG")
    probabilities = torch.softmax(logits.detach(), dim=1)[0].cpu().tolist()
    return probabilities, base64.b64encode(buffer.getvalue()).decode()
