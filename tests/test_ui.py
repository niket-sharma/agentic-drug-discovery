from pathlib import Path

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from workbench.cli import main
from workbench.ui.app import create_app

FIXTURE = Path(__file__).resolve().parents[1] / "evals/fixtures/egfr_run.json"


def test_viewer_access_to_verified_artifacts(tmp_path):
    out = tmp_path / "<run>"
    assert main(["run", "--input", str(FIXTURE), "--out", str(out)]) == 0
    with TestClient(create_app(tmp_path)) as viewer:
        url = "/runs/%3Crun%3E"
        response = viewer.get(url)
        assert response.status_code == 200
        assert "&lt;run&gt;" in response.text
        assert "bond_lengths" in response.text
        assert "pose-0.sdf" in response.text
        assert "pose-4.sdf" not in response.text
        assert viewer.get(url + "/files/artifacts/pose-4.sdf").status_code == 404
        assert viewer.get(url + "/files/artifacts/pose-0.sdf").status_code == 200
        assert viewer.get(url + "/files/input.json").status_code == 404
        assert viewer.get(url + "/files/manifest.json").status_code == 200
        (out / "dossier.json").write_text("{}")
        assert viewer.get(url).status_code == 404
