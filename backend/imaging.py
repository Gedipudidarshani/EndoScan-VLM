"""DICOM decoding shared by the API and the dataset script."""
import numpy as np
import pydicom
from PIL import Image


def dicom_to_image(source) -> Image.Image:
    """Read a DICOM path or file object into a percentile-windowed 8-bit grayscale image."""
    ds = pydicom.dcmread(source)
    pixels = ds.pixel_array.astype(np.float32)
    if pixels.ndim != 2:
        raise ValueError("Only single-frame grayscale DICOM is supported")
    low, high = np.percentile(pixels, (1, 99))
    pixels = np.clip((pixels - low) / max(high - low, 1e-6), 0, 1)
    if ds.get("PhotometricInterpretation") == "MONOCHROME1":
        pixels = 1 - pixels
    return Image.fromarray((pixels * 255).astype(np.uint8))
