import subprocess
from pathlib import Path

import pytest

pytest.importorskip("posebusters")

from workbench.docking_qc.posebusters_gate import check_pose
from workbench.docking_qc.vina_runner import DockBox, dock

FIXTURE = Path(__file__).resolve().parents[1] / "evals/fixtures/egfr"
ERLOTINIB = "C#Cc1cccc(Nc2ncnc3cc(OCCOC)c(OCCOC)cc23)c1"
BAD = "C#Cc1cccc(Nc2ncnc3cc(OCCOC)c(OCCO)cc23)c1"


def test_fixture_pose_qc():
    assert check_pose(FIXTURE / "erlotinib.sdf", FIXTURE / "receptor.pdb", ERLOTINIB) == []
    assert "bond_lengths" in check_pose(FIXTURE / "clash.sdf", FIXTURE / "receptor.pdb", BAD)
    assert "POSE_STEREOCHEMISTRY_OR_IDENTITY_MISMATCH" in check_pose(
        FIXTURE / "erlotinib.sdf", FIXTURE / "receptor.pdb", BAD
    )


def test_docking_timeout_and_receptor_mapping(monkeypatch):
    def timeout(command, **kwargs):
        assert kwargs["timeout"] == 1
        raise subprocess.TimeoutExpired(command, 1)

    monkeypatch.setattr(subprocess, "run", timeout)
    box = DockBox(center=(22.0, 0.0, 52.0), size=(20.0, 20.0, 20.0), timeout=1.0)
    with pytest.raises(RuntimeError, match="wall-time limit"):
        dock(FIXTURE / "receptor.pdb", FIXTURE / "receptor.pdbqt", ERLOTINIB, "P00533", box, 42)
    with pytest.raises(ValueError, match="requested UniProt"):
        dock(FIXTURE / "receptor.pdb", FIXTURE / "receptor.pdbqt", ERLOTINIB, "P04637", box, 42)
