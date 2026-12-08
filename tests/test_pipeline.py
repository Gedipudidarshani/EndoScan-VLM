import pandas as pd
import pytest

from scripts.common import binary_metrics, patient_split
from scripts.prepare_dataset import make_template, validate


def test_template_picks_t2_and_blank_labels_fail(tmp_path):
    (tmp_path / "a").mkdir()
    index = pd.DataFrame({"patient_id": ["p", "p"], "series_id": ["s1", "s2"], "image_path": ["a", "a"],
                          "description": ["T1 DIXON", "SAG t2_blade"]})
    template = make_template(index)
    assert list(template["series_id"]) == ["s2"]
    validate(template, tmp_path, require_labels=False)
    with pytest.raises(ValueError):
        validate(template.replace("", None), tmp_path)


def test_split_never_shares_patients():
    table = pd.DataFrame({"patient_id": [i // 2 for i in range(100)], "label": [(i // 2) % 2 for i in range(100)]})
    ids = [set(part["patient_id"]) for part in patient_split(table, 20)]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])


def test_metrics():
    scores = binary_metrics([0, 0, 1, 1], [0.1, 0.9, 0.8, 0.2])
    assert scores["sensitivity"] == scores["specificity"] == 0.5
