import json
import sys
import time

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("Bio")

from fastapi.testclient import TestClient

from workbench.folding_jobs.adapters import (
    FoldingJob,
    ProviderConfig,
    WorkerConfig,
    prepare,
)
from workbench.folding_jobs.server import create_app
from workbench.protein_folding.backends.base import FoldingRequest

PREDICTOR = """
from pathlib import Path
import json, sys, time
if '--pause' in sys.argv:
    time.sleep(30)
dest = Path(sys.argv[sys.argv.index('--out_dir') + 1]) / 'boltz_results_query/predictions/query'
dest.mkdir(parents=True)
(dest / 'query_model_0.cif').write_text('''data_query
loop_
_atom_site.label_atom_id
_atom_site.auth_asym_id
_atom_site.auth_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.B_iso_or_equiv
_atom_site.pdbx_PDB_model_num
CA A 1 ? 91 1
CA A 2 ? 92 1
CA A 3 ? 93 1
''')
(dest / 'confidence_query_model_0.json').write_text(json.dumps({'ptm': 0.8, 'iptm': 0.7}))
"""


def wait_for_status(client, identifier, expected):
    end = time.monotonic() + 5
    while time.monotonic() < end:
        current = client.get(f"/jobs/{identifier}").json()
        if current["status"] == expected:
            return current
        time.sleep(0.02)
    raise AssertionError(f"wanted {expected}, received {current}")


def provider(tmp_path, flags=None, timeout=10.0):
    script = tmp_path / "predictor.py"
    script.write_text(PREDICTOR)
    return ProviderConfig(
        executable=sys.executable,
        prefix_args=[str(script)],
        flags=flags or [],
        version="test-runtime",
        weight_sha256="a" * 64,
        license_ref="fixture",
        timeout=timeout,
    )


@pytest.mark.parametrize("name", ["boltz2", "openfold3", "af3_academic"])
def test_native_request_format(tmp_path, name):
    job = FoldingJob(
        backend=name,
        request=FoldingRequest(sequence="AAA", ligand_smiles="CCO", seed=19),
    )
    command = prepare(job, provider(tmp_path), tmp_path)
    assert command[0] == sys.executable
    if name == "boltz2":
        payload = json.loads((tmp_path / "query.yaml").read_bytes())
        assert payload["properties"] == [{"affinity": {"binder": "B"}}]
        assert command[command.index("--seed") + 1] == "19"
    elif name == "openfold3":
        payload = json.loads((tmp_path / "query.json").read_bytes())
        assert payload["queries"]["query"]["chains"][1]["smiles"] == "CCO"
        assert json.loads((tmp_path / "runner.yml").read_bytes())[
            "experiment_settings"
        ]["seeds"] == [19]
    else:
        payload = json.loads((tmp_path / "query.json").read_bytes())
        assert payload["modelSeeds"] == [19]
        assert payload["dialect"] == "alphafold3"
        assert payload["sequences"][1]["ligand"]["smiles"] == "CCO"


def test_job_completion_integrity_and_restart(tmp_path):
    cfg = WorkerConfig(
        providers={"boltz2": provider(tmp_path), "af3_academic": provider(tmp_path)}
    )
    spool = tmp_path / "spool"
    with TestClient(create_app(spool, cfg)) as client:
        job = {
            "backend": "boltz2",
            "request": {"sequence": "AAA", "ligand_smiles": "CCO"},
        }
        rsp = client.post("/jobs", json=job)
        assert rsp.status_code == 202
        identifier = rsp.json()["id"]
        state = wait_for_status(client, identifier, "SUCCEEDED")
        assert state["artifact_sha256"] is not None
        assert client.get(f"/jobs/{identifier}/structure").status_code == 200
        assert client.get(f"/jobs/{identifier}/result").json()["iptm"] == 0.7
        assert (
            client.post("/jobs", json={**job, "backend": "af3_academic"}).status_code
            == 400
        )
        (spool / identifier / "prediction.cif").write_bytes(b"modified")
        assert client.get(f"/jobs/{identifier}/structure").status_code == 409
    with TestClient(create_app(spool, cfg)) as client:
        assert client.get(f"/jobs/{identifier}").json()["status"] == "SUCCEEDED"


def test_queue_cancel_and_timeout(tmp_path):
    job = {"backend": "boltz2", "request": {"sequence": "AAA"}}
    cfg = WorkerConfig(
        providers={"boltz2": provider(tmp_path, ["--pause"], timeout=1.0)}
    )
    with TestClient(create_app(tmp_path / "spool", cfg)) as client:
        identifier = client.post("/jobs", json=job).json()["id"]
        wait_for_status(client, identifier, "RUNNING")
        assert client.delete(f"/jobs/{identifier}").json()["status"] == "CANCELLED"
        timed = client.post("/jobs", json=job).json()["id"]
        wait_for_status(client, timed, "TIMED_OUT")
