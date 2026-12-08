"""Predict one image with a trained model.

    python scripts/predict_image.py scan.png --symptoms "pelvic pain"
    python scripts/predict_image.py scan.png --arch cnn --model models/endoscan_cnn.pth
"""
import argparse
import sys
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.model import CLASS_NAMES, MAX_LENGTH, TEXT_MODEL, load_vlm_model, preprocess  # noqa: E402
from scripts.cnn import EndoScanCNN  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("image", type=Path)
    parser.add_argument("--symptoms", default="")
    parser.add_argument("--arch", choices=["vlm", "cnn"], default="vlm")
    parser.add_argument("--model", type=Path, default=Path("models/endoscan_best_model.pth"))
    args = parser.parse_args()
    if not args.model.is_file():
        raise SystemExit(f"No checkpoint at {args.model}. Train a model first.")
    tensor = preprocess(Image.open(args.image).convert("RGB"))[None]
    with torch.no_grad():
        if args.arch == "cnn":
            model = EndoScanCNN()
            model.load_state_dict(torch.load(args.model, map_location="cpu", weights_only=True))
            logits = model.eval()(tensor)
        else:
            if not args.symptoms.strip():
                raise SystemExit("--symptoms is required for the multimodal model")
            model, _ = load_vlm_model(args.model)
            text = AutoTokenizer.from_pretrained(TEXT_MODEL)(
                args.symptoms, max_length=MAX_LENGTH, padding="max_length", truncation=True, return_tensors="pt")
            logits = model(tensor, text["input_ids"], text["attention_mask"])[0]
    probs = logits.softmax(1)[0]
    top = int(probs.argmax())
    print(f"Research output only: {CLASS_NAMES[top]} (uncalibrated score {probs[top]:.3f})")


if __name__ == "__main__":
    main()
