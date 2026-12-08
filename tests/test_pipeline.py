import numpy as np
import pandas as pd
import pydicom
import pytest
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, generate_uid

from endoscan import data, train
from endoscan.infer import Predictor
from endoscan.synthetic import synthetic_table


def write_dicom(path, number):
    meta = FileMetaDataset()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.MediaStorageSOPClassUID = MRImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    ds = Dataset()
    ds.file_meta = meta
    ds.SeriesDescription, ds.InstanceNumber = "SAG t2_blade", number
    ds.Rows, ds.Columns, ds.SamplesPerPixel, ds.PhotometricInterpretation = 32, 24, 1, "MONOCHROME2"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 0
    ds.PixelData = (np.arange(32 * 24, dtype=np.uint16) + number).tobytes()
    pydicom.dcmwrite(path, ds, enforce_file_format=True)


def test_dicom_index_and_load(tmp_path):
    series = tmp_path / "Patient 0" / "Series 0001"
    series.mkdir(parents=True)
    for i in range(5):
        write_dicom(series / f"{i}.dcm", i + 1)
    index = data.pick_series(data.index_dataset(tmp_path))
    assert index.loc[0, "patient_id"] == "Patient 0"
    images = data.load_series(series, 3)
    assert len(images) == 3 and data.to_tensor(images[0], 64).shape == (3, 64, 64)


def test_blank_labels_rejected(tmp_path):
    path = tmp_path / "labels.csv"
    pd.DataFrame({"patient_id": ["a"], "series_path": ["x"], "symptoms": [""], "label": [""]}).to_csv(path, index=False)
    with pytest.raises(ValueError):
        data.read_labels(path)


def test_tiny_cohort_rejected():
    with pytest.raises(ValueError):
        train.check_enough_data(synthetic_table(5), 5)


def test_metrics():
    result = train.metrics([0, 0, 1, 1], [0.1, 0.9, 0.8, 0.2])
    assert result["sensitivity"] == 0.5 and result["specificity"] == 0.5


def test_train_then_predict(tmp_path):
    train.main(["--synthetic", "--folds", "2", "--epochs", "1", "--out", str(tmp_path)])
    predictor = Predictor(tmp_path / "model.pt")
    images = [data.Image.new("RGB", (64, 64), 100)] * 2
    probability, overlays = predictor.predict(images, "pelvic pain")
    assert predictor.synthetic and 0 <= probability <= 1 and overlays[0].shape == (64, 64, 3)


def test_missing_checkpoint(tmp_path):
    with pytest.raises(FileNotFoundError):
        Predictor(tmp_path / "none.pt")
