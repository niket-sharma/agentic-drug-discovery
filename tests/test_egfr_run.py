from pathlib import Path

import pytest

pytest.importorskip("xgboost")

from workbench.cli import main
from workbench.shared.schemas import Dossier

FIXTURE = Path(__file__).resolve().parents[1] / "evals/fixtures/egfr_run.json"


def test_offline_egfr_run_and_supervisor_agree(tmp_path):
    dossiers = []
    for command in ("run", "supervise"):
        run = tmp_path / command
        assert main([command, "--input", str(FIXTURE), "--out", str(run)]) == 0
        assert main(["verify", str(run)]) == 0
        dossiers.append(Dossier.model_validate_json((run / "dossier.json").read_bytes()))
    normal, agent = dossiers
    assert normal.ranked_ids == agent.ranked_ids == ["erlotinib"]
    assert normal.candidate_outcomes == agent.candidate_outcomes
    good, duplicate, invalid, outside, bad = normal.candidate_outcomes
    assert good.evidence["docking"].status == "OK"
    assert duplicate.validation.duplicate_of == "erlotinib"
    assert invalid.validation.rejection_reasons == ["INVALID_SMILES"]
    assert outside.evidence["qsar"].rejection_reasons == ["OUT_OF_DOMAIN"]
    assert "bond_lengths" in bad.evidence["docking"].rejection_reasons
