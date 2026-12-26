import pytest

pytest.importorskip("xgboost")

from workbench.chemistry.validation import parse_smiles
from workbench.retrosynthesis.planner import estimate


def test_brics_heuristic_has_no_route_claim():
    result = estimate(parse_smiles("CC(=O)Oc1ccccc1C(=O)O")[1])
    assert result.fragments
    assert 1 <= result.sa_score <= 10
    assert "No reaction route" in result.limitation
