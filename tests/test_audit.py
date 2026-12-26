import json
from dataclasses import replace
from pathlib import Path

import pytest

from workbench.pipeline import RDKIT, run
from workbench.shared.audit import stage_run, verify_run
from workbench.shared.schemas import RunRequest

FIXTURE = Path(__file__).resolve().parents[1] / "evals" / "fixtures" / "demo.json"


def test_manifest_checks_provenance_and_inventory(tmp_path):
    root = tmp_path / "run"
    request = RunRequest.model_validate_json(FIXTURE.read_bytes())
    manifest = run(request, RDKIT, root)
    assert verify_run(root) == manifest
    assert manifest.seeds == {"request": 42}
    assert manifest.provider_versions == {"rdkit": RDKIT.version}
    assert manifest.dependency_lock_sha256 is not None
    assert manifest.input_sha256 == manifest.artifacts["input.json"].sha256

    unexpected = root / "extra"
    unexpected.write_text("extra")
    with pytest.raises(ValueError, match="unexpected artifacts"):
        verify_run(root)
    unexpected.unlink()

    (root / "trace.jsonl").unlink()
    with pytest.raises(ValueError, match="missing run files"):
        verify_run(root)


def test_verification_rejects_path_traversal_and_symlinks(tmp_path):
    root = tmp_path / "run"
    request = RunRequest.model_validate_json(FIXTURE.read_bytes())
    run(request, RDKIT, root)
    path = root / "manifest.json"
    manifest = json.loads(path.read_bytes())
    manifest["artifacts"]["../outside.json"] = manifest["artifacts"]["input.json"]
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="missing artifacts"):
        verify_run(root)

    outside = tmp_path / "outside.json"
    outside.write_bytes(FIXTURE.read_bytes())
    (root / "input.json").unlink()
    (root / "input.json").symlink_to(outside)
    with pytest.raises(ValueError, match="expected a regular file"):
        verify_run(root)


def test_interrupted_run_cleans_up_and_allows_retry(tmp_path):
    root = tmp_path / "run"
    request = RunRequest.model_validate_json(FIXTURE.read_bytes())

    def fail(_molecule):
        raise RuntimeError("descriptor failed")

    with pytest.raises(RuntimeError, match="descriptor failed"):
        run(request, replace(RDKIT, qed=fail), root)
    assert list(tmp_path.iterdir()) == []

    with pytest.raises(OSError, match="write interrupted"):
        with stage_run(root) as staging:
            (staging / "input.json").write_bytes(FIXTURE.read_bytes())
            raise OSError("write interrupted")
    assert list(tmp_path.iterdir()) == []

    run(request, RDKIT, root)
    verify_run(root)


def test_no_overwrite_or_concurrent_publication(tmp_path):
    root = tmp_path / "run"
    request = RunRequest.model_validate_json(FIXTURE.read_bytes())
    with pytest.raises(ValueError, match="without a manifest"):
        with stage_run(root):
            with pytest.raises(FileExistsError, match="reserved"):
                run(request, RDKIT, root)

    manifest = run(request, RDKIT, root)
    with pytest.raises(FileExistsError, match="already exists"):
        run(request, RDKIT, root)
    assert verify_run(root) == manifest
