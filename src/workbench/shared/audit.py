import hashlib
import json
import os
import stat
import subprocess
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from pydantic import BaseModel

from workbench.shared.schemas import Artifact, RunManifest

_REQUIRED_FILES = {"input.json", "config.json", "dossier.json", "trace.jsonl"}
_MANIFEST_NAME = "manifest.json"


def json_bytes(model: BaseModel) -> bytes:
    serialized = json.dumps(
        model.model_dump(mode="json"),
        sort_keys=True,
        ensure_ascii=True,
        allow_nan=False,
        separators=(",", ":"),
    )
    return serialized.encode("utf-8") + b"\n"


def digest_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@contextmanager
def stage_run(destination: Path) -> Iterator[Path]:
    if os.path.lexists(destination):
        raise FileExistsError(f"run directory already exists: {destination}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    reservation = destination.with_name(f".{destination.name}.workbench-lock")
    try:
        reservation.mkdir()
    except FileExistsError as error:
        raise FileExistsError(f"run directory is reserved: {destination}") from error

    try:
        if os.path.lexists(destination):
            raise FileExistsError(f"run directory already exists: {destination}")
        with tempfile.TemporaryDirectory(
            dir=destination.parent, prefix=".workbench-stage-"
        ) as temp:
            staging = Path(temp) / "run"
            staging.mkdir()
            yield staging
            if not (staging / _MANIFEST_NAME).is_file():
                raise ValueError("cannot publish a run without a manifest")
            if os.path.lexists(destination):
                raise FileExistsError(f"run directory already exists: {destination}")
            staging.rename(destination)
    finally:
        reservation.rmdir()


def inventory(root: Path) -> dict[str, Artifact]:
    if not stat.S_ISDIR(root.lstat().st_mode):
        raise ValueError("run path must be a directory owned by the run")

    files: dict[str, Artifact] = {}

    def raise_walk_error(error: OSError) -> None:
        raise error

    for directory, dirs, names in os.walk(root, onerror=raise_walk_error):
        parent = Path(directory)
        for dirname in dirs:
            if not stat.S_ISDIR((parent / dirname).lstat().st_mode):
                raise ValueError(f"unsupported directory entry: {parent / dirname}")
        for name in names:
            path = parent / name
            relative = path.relative_to(root).as_posix()
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode):
                raise ValueError(f"expected a regular file: {relative}")
            if relative != _MANIFEST_NAME:
                files[relative] = Artifact(sha256=digest_file(path), size_bytes=info.st_size)

    missing = _REQUIRED_FILES - files.keys()
    if missing:
        raise ValueError(f"missing run files: {', '.join(sorted(missing))}")
    return files


def verify_run(root: Path) -> RunManifest:
    actual = inventory(root)
    manifest = RunManifest.model_validate_json((root / _MANIFEST_NAME).read_bytes())
    listed = manifest.artifacts
    if missing := listed.keys() - actual.keys():
        raise ValueError(f"missing artifacts: {', '.join(sorted(missing))}")
    if unexpected := actual.keys() - listed.keys():
        raise ValueError(f"unexpected artifacts: {', '.join(sorted(unexpected))}")
    for name, artifact in actual.items():
        if artifact != listed[name]:
            raise ValueError(f"artifact size or SHA-256 mismatch: {name}")
    if manifest.input_sha256 != actual["input.json"].sha256:
        raise ValueError("manifest input checksum mismatch")
    if manifest.config_sha256 != actual["config.json"].sha256:
        raise ValueError("manifest config checksum mismatch")
    return manifest


def source_provenance() -> tuple[str | None, str | None]:
    # An editable install can identify its own lockfile. A wheel may omit it.
    root = Path(__file__).resolve().parents[3]
    lock = root / "uv.lock"
    if not lock.is_file():
        return None, None

    revision = None
    if (root / ".git").exists():
        try:
            result = subprocess.run(
                ["git", "rev-parse", "--verify", "HEAD"],
                cwd=root,
                capture_output=True,
                text=True,
                timeout=2,
                check=True,
            )
            revision = result.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
    return revision, digest_file(lock)
