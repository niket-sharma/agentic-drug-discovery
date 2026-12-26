import json
from pathlib import Path

import pytest

pytest.importorskip("xgboost")

from workbench.admet_qsar.admet_filters import property_filters
from workbench.admet_qsar.data_prep import load_activity, scaffold_split, to_pic50
from workbench.admet_qsar.model import QSARModel, conformal_radius
from workbench.chemistry.validation import parse_smiles

FIXTURES = Path(__file__).resolve().parents[1] / "evals/fixtures"


def test_scaffold_splits_and_unit_conversion():
    rows, exclusions = load_activity(FIXTURES / "egfr/activity.csv")
    splits = scaffold_split(rows, 42)
    groups = [{row.scaffold for row in batch} for batch in splits.values()]
    assert sum(map(len, groups)) == len(set.union(*groups))
    assert to_pic50(50, "nM") == pytest.approx(7.30103)
    assert to_pic50(0.05, "uM") == pytest.approx(7.30103)
    assert exclusions["conflicting_measurements"] > 0
    with pytest.raises(ValueError):
        to_pic50(-10, "nM")
    with pytest.raises(ValueError, match="INSUFFICIENT_CALIBRATION_DATA"):
        conformal_radius([1, 2], 0.9)


def test_model_interval_and_applicability_domain():
    digest = json.loads((FIXTURES / "egfr_run.json").read_bytes())["cpu"]["model_sha256"]
    path = FIXTURES / "egfr/qsar.json"
    with pytest.raises(ValueError, match="digest"):
        QSARModel.load(path, "0" * 64)
    model = QSARModel.load(path, digest)
    molecule = parse_smiles("CCCC")[1]
    result = model.predict(molecule)
    assert result == model.predict(molecule)
    assert result.lower < result.pic50 < result.upper
    assert not result.in_domain
    assert result.max_training_similarity < 0.35
    assert property_filters(molecule).lipinski_violations == 0
