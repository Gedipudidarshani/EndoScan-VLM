"""Streamlit demo: streamlit run app.py -- --checkpoint runs/latest/model.pt"""
import argparse
import tempfile
from pathlib import Path

import streamlit as st
from PIL import Image

from endoscan.data import load_series, read_dicom
from endoscan.infer import Predictor

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", default="runs/latest/model.pt")
args, _ = parser.parse_known_args()

st.set_page_config(page_title="EndoScan-VLM research prototype", layout="wide")
st.title("EndoScan-VLM")
st.warning("Research prototype. Not a medical device. Do not use for diagnosis or treatment decisions.")


@st.cache_resource
def load(path):
    return Predictor(path)


try:
    predictor = load(args.checkpoint) if Path(args.checkpoint).is_file() else None
except Exception as error:
    st.error(f"Could not load checkpoint: {error}")
    st.stop()

if predictor is None:
    st.info("No trained checkpoint found. You can view scans, but predictions are disabled.")
elif predictor.synthetic:
    st.error("This checkpoint was trained on SYNTHETIC images. Its output has no clinical meaning.")

uploads = st.file_uploader("DICOM slices of one series, or PNG/JPG images",
                           type=["dcm", "png", "jpg", "jpeg"], accept_multiple_files=True)
symptoms = st.text_area("Symptoms and history (no names or identifiers)")

images = []
if uploads:
    with tempfile.TemporaryDirectory() as folder:
        dicoms = [u for u in uploads if u.name.lower().endswith(".dcm")]
        for i, upload in enumerate(dicoms):
            Path(folder, f"{i:05d}.dcm").write_bytes(upload.getvalue())
        try:
            count = predictor.config.num_slices if predictor else 8
            if len(dicoms) == 1:
                images = [read_dicom(Path(folder, "00000.dcm"))]
            elif dicoms:
                images = load_series(folder, count)
            images += [Image.open(u).convert("RGB") for u in uploads if u not in dicoms]
        except Exception as error:
            st.error(f"Could not read the upload: {error}")
            st.stop()
    st.image(images, width=180)

if st.button("Analyse", disabled=predictor is None or not images or not symptoms.strip()):
    probability, overlays = predictor.predict(images, symptoms)
    st.metric("Model score for endometriosis (uncalibrated)", f"{probability:.2f}")
    st.image(overlays, width=224)
    st.caption("Red shows image regions that raised the score. It is not a lesion segmentation.")
