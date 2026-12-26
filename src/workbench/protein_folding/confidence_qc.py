import csv
import gzip
import json
from pathlib import Path
from statistics import mean
from typing import Annotated

from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from pydantic import Field, TypeAdapter

from workbench.protein_folding.backends.base import FoldingResult, ResidueConfidence
from workbench.shared.schemas import Contract, Residue


def read_confidence(path: Path) -> list[ResidueConfidence]:
    cif = MMCIF2Dict(str(path))  # type: ignore[no-untyped-call]
    rows = zip(
        cif["_atom_site.label_atom_id"],
        cif["_atom_site.auth_asym_id"],
        cif["_atom_site.auth_seq_id"],
        cif["_atom_site.pdbx_PDB_ins_code"],
        cif["_atom_site.B_iso_or_equiv"],
        cif["_atom_site.pdbx_PDB_model_num"],
        strict=True,
    )
    results = [
        ResidueConfidence(
            chain=chain, position=int(position), insertion="" if insertion in {"?", "."} else insertion,
            plddt=float(score),
        )
        for atom, chain, position, insertion, score, model in rows
        if atom == "CA" and model == "1"
    ]
    if not results or len({residue_key(r) for r in results}) != len(results):
        raise ValueError("CIF must contain unique first-model C-alpha residue mappings")
    return results


def residue_key(residue: Residue) -> tuple[str, int, str]:
    return residue.chain, residue.position, residue.insertion


PaeMatrix = TypeAdapter(list[list[Annotated[float, Field(ge=0, allow_inf_nan=False)]]])


def read_pae(path: Path, size: int) -> list[list[float]]:
    raw = gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()
    data = json.loads(raw)
    try:
        matrix = PaeMatrix.validate_python(data[0]["predicted_aligned_error"], strict=True)
    except (KeyError, IndexError, TypeError) as error:
        raise ValueError("invalid PAE document") from error
    if len(matrix) != size or any(len(row) != size for row in matrix):
        raise ValueError("PAE dimensions do not match the structure")
    return matrix


class ConfidenceQC(Contract):
    numbering: str = "mmcif_author"
    mean_pocket_plddt: float | None = None
    mean_pocket_pae: float | None = None
    missing_pocket_residues: list[Residue]
    low_confidence_residues: list[Residue]
    pocket_evaluated: bool
    reasons: list[str]


def check_confidence(
    result: FoldingResult, pocket: list[Residue], *, pocket_min: float = 70, iptm_min: float = 0.6
) -> ConfidenceQC:
    indices = {residue_key(residue): index for index, residue in enumerate(result.per_residue)}
    keys = list(dict.fromkeys(residue_key(residue) for residue in pocket))
    missing = [Residue(chain=c, position=p, insertion=i) for c, p, i in keys if (c, p, i) not in indices]
    mapped = [indices[key] for key in keys if key in indices]
    matrix = read_pae(result.pae, len(result.per_residue)) if result.pae else None
    plddt = mean(result.per_residue[i].plddt for i in mapped) if mapped and not missing else None
    pae = mean(matrix[i][j] for i in mapped for j in mapped) if matrix and plddt is not None else None
    reasons = []
    if missing:
        reasons.append("UNMAPPED_POCKET")
    if plddt is not None and plddt < pocket_min:
        reasons.append("LOW_POCKET_PLDDT")
    if result.iptm is not None and result.iptm < iptm_min:
        reasons.append("LOW_IPTM")
    return ConfidenceQC(
        mean_pocket_plddt=plddt, mean_pocket_pae=pae, missing_pocket_residues=missing,
        low_confidence_residues=[r for r in result.per_residue if r.plddt < 50],
        pocket_evaluated=bool(pocket), reasons=reasons,
    )


class Variant(Contract):
    protein_variant: str
    pathogenicity: Annotated[float, Field(ge=0, le=1)]
    classification: str


def hotspots(path: Path, top_k: int) -> list[Variant]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as stream:
        variants = [
            Variant(protein_variant=row["protein_variant"], pathogenicity=float(row["am_pathogenicity"]),
                    classification=row["am_class"])
            for row in csv.DictReader(stream)
        ]
    return sorted(variants, key=lambda v: (-v.pathogenicity, v.protein_variant))[:top_k]
