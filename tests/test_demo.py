import json
import subprocess
import sys
from pathlib import Path

from workbench.cli import main
from workbench.shared.schemas import Dossier

FIXTURE = Path(__file__).resolve().parents[1] / "evals" / "fixtures" / "demo.json"


def test_offline_demo(tmp_path):
    dossiers = []
    for name in ("first", "second"):
        run_dir = tmp_path / name
        assert main(["run", "--offline", "--input", str(FIXTURE), "--out", str(run_dir)]) == 0
        assert main(["verify", str(run_dir)]) == 0
        assert (run_dir / "input.json").read_bytes() == FIXTURE.read_bytes()
        dossiers.append((run_dir / "dossier.json").read_bytes())

    assert dossiers[0] == dossiers[1]
    dossier = Dossier.model_validate_json(dossiers[0])
    assert dossier.ranking_policy == "descriptor_only"
    assert dossier.ranked_ids == ["d", "a"]
    a, b, c, d = dossier.candidate_outcomes
    assert [a.id, b.id, c.id, d.id] == ["a", "b", "c", "d"]
    assert a.validation.payload.canonical_smiles == "CCO"
    assert b.validation.duplicate_of == "a"
    assert b.validation.status == "DUPLICATE"
    assert b.descriptors.status == "SKIPPED"
    assert c.validation.rejection_reasons == ["INVALID_SMILES"]
    assert c.validation.status == "REJECTED"
    assert d.descriptors.status == "OK"
    assert "potency" in dossier.missing_evidence

    (tmp_path / "second" / "dossier.json").write_bytes(dossiers[1].replace(b"QED", b"qed", 1))
    assert main(["verify", str(tmp_path / "second")]) == 1


def test_all_invalid_batch_and_duplicate_ids(tmp_path):
    input_file = tmp_path / "request.json"
    output = tmp_path / "run"
    data = json.loads(FIXTURE.read_bytes())
    data["candidates"] = [
        {"id": "a", "smiles": "C1CC"},
        {"id": "b", "smiles": ""},
        {"id": "c", "smiles": "  "},
        {"id": "d", "smiles": "CC\nO"},
    ]
    input_file.write_text(json.dumps(data))
    command = ["run", "--input", str(input_file), "--out"]
    assert main([*command, str(output)]) == 0
    dossier = Dossier.model_validate_json((output / "dossier.json").read_bytes())
    assert not dossier.ranked_ids
    assert all(c.validation.status == "REJECTED" for c in dossier.candidate_outcomes)

    data["candidates"][1]["id"] = "a"
    input_file.write_text(json.dumps(data))
    invalid = tmp_path / "invalid"
    assert main([*command, str(invalid)]) == 2
    assert not invalid.exists()


def test_module_entry_point(tmp_path):
    output = tmp_path / "run"
    command = [sys.executable, "-m", "workbench.cli"]
    subprocess.run(
        [*command, "run", "--offline", "--input", str(FIXTURE), "--out", str(output)],
        check=True,
    )
    subprocess.run([*command, "verify", str(output)], check=True)
