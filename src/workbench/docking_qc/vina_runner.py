import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated

from pydantic import Field

from workbench.shared.schemas import Contract


class DockBox(Contract):
    center: tuple[float, float, float]
    size: tuple[float, float, float]
    exhaustiveness: Annotated[int, Field(ge=1, le=128)] = 4
    timeout: Annotated[float, Field(gt=0, le=3600)] = 90.0


class DockedPose(Contract):
    score: float
    version: str
    pdbqt: str
    sdf: str


def check_receptor_frame(pdb: Path, pdbqt: Path, accession: str) -> None:
    source = pdb.read_text(encoding="ascii").splitlines()
    if not any(line.startswith("DBREF ") and line[33:41].strip() == accession for line in source):
        raise ValueError("receptor lacks the requested UniProt mapping")

    def backbone(lines: list[str]) -> set[str]:
        return {line[21:27] + line[30:54] for line in lines
                if line.startswith("ATOM  ") and line[12:16].strip() == "CA"}

    prepared = backbone(pdbqt.read_text(encoding="ascii").splitlines())
    if not prepared or not prepared <= backbone(source):
        raise ValueError("prepared receptor does not share the mapped coordinate frame")


def dock(pdb: Path, pdbqt: Path, canonical: str, accession: str, box: DockBox, seed: int) -> DockedPose:
    if any(length <= 0 for length in box.size):
        raise ValueError("docking box dimensions must be positive")
    check_receptor_frame(pdb, pdbqt, accession)
    with TemporaryDirectory(prefix="workbench-vina-") as directory:
        result = Path(directory) / "result.json"
        command = [sys.executable, "-m", "workbench.docking_qc.vina_worker",
                   str(pdbqt.resolve()), str(result)]
        try:
            subprocess.run(
                command, input=json.dumps({"smiles": canonical, "box": box.model_dump(), "seed": seed}),
                check=True, text=True, capture_output=True, timeout=box.timeout,
            )
        except subprocess.CalledProcessError as error:
            raise RuntimeError(f"Vina worker failed: {error.stderr.strip()[-1000:]}") from error
        except subprocess.TimeoutExpired as error:
            raise RuntimeError("Vina worker exceeded its wall-time limit") from error
        return DockedPose.model_validate_json(result.read_bytes())
