"""Streamlit client for the EndoScan-VLM API."""
import base64
import json
import os
from datetime import datetime, timezone

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(page_title="EndoScan-VLM research prototype", layout="wide")
st.title("EndoScan-VLM")
st.warning("Clinical research prototype. Not a medical device. Do not use it for diagnosis or treatment. "
           "Do not enter names or other identifiers.")

left, right = st.columns(2)
with left:
    upload = st.file_uploader("Scan (PNG, JPG or DICOM)", type=["png", "jpg", "jpeg", "dcm"])
    if upload and not upload.name.lower().endswith(".dcm"):
        st.image(upload, caption="Scan preview", width=400)
    symptoms = st.text_area("Symptoms and history", height=130)
    submitted = st.button("Analyse", type="primary")

with right:
    if submitted:
        st.session_state.pop("report", None)
        if not upload or not symptoms.strip():
            st.error("Provide both a scan and a symptom description.")
        else:
            try:
                response = requests.post(f"{API_URL}/predict", data={"symptoms": symptoms},
                                         files={"file": (upload.name, upload.getvalue())}, timeout=120)
                if response.ok:
                    st.session_state["report"] = {"file": upload.name, "result": response.json(),
                                                  "created_utc": datetime.now(timezone.utc).isoformat()}
                else:
                    st.error(f"Request rejected ({response.status_code}): {response.json().get('detail')}")
            except (requests.RequestException, ValueError) as error:
                st.error(f"Could not reach the API at {API_URL}: {error}")

    report = st.session_state.get("report")
    if report:
        result = report["result"]
        if not result["weights_loaded"]:
            st.info(result["message"])
        else:
            badge = st.error if result["prediction"] == "Endometriosis Detected" else st.success
            badge(f"Model output: {result['prediction']}")
            st.metric("Model confidence (uncalibrated)", f"{result['confidence']:.1%}")
            st.image(base64.b64decode(result["gradcam_heatmap"]), width=450, caption="Grad-CAM overlay")
            st.caption("Highlighted areas influenced the model output. They are not a lesion segmentation.")
            st.bar_chart(result["probabilities"])
        st.download_button("Download JSON report", json.dumps(report, indent=2),
                           "endoscan_report.json", "application/json")
