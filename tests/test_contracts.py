import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from workbench.shared.schemas import MoleculeIdentity, RunRequest, StageResult

FIXTURE = Path(__file__).resolve().parents[1] / "evals" / "fixtures" / "demo.json"


def test_request_defaults_and_strict_validation():
    data = json.loads(FIXTURE.read_bytes())
    data.pop("seed")
    request = RunRequest.model_validate(data)
    assert request.seed == 42
    assert request.schema_version == 1

    for change in (
        {"seed": "42"},
        {"candidates": []},
        {"unexpected": True},
        {"schema_version": True},
        {"schema_version": 1.0},
        {"schema_version": 2},
    ):
        with pytest.raises(ValidationError):
            RunRequest.model_validate({**data, **change})


def test_result_contracts():
    example = {
        "stage": "validate_smiles",
        "subject_id": "a",
        "provider": "rdkit",
        "evidence_source": "computed",
    }
    result = StageResult[MoleculeIdentity].model_validate(
        {**example, "status": "OK", "payload": {"canonical_smiles": "CCO"}}
    )
    assert result.payload == MoleculeIdentity(canonical_smiles="CCO")

    result = StageResult[MoleculeIdentity].model_validate(
        {**example, "status": "REJECTED", "rejection_reasons": ["INVALID_SMILES"]}
    )
    assert result.rejection_reasons == ["INVALID_SMILES"]

    for status in ("REJECTED", "DUPLICATE", "SKIPPED", "ERROR"):
        with pytest.raises(ValidationError):
            StageResult[MoleculeIdentity].model_validate({**example, "status": status})
