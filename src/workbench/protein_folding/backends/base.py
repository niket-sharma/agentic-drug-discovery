from pathlib import Path
from typing import Annotated, Protocol, Self

from pydantic import Field, model_validator

from workbench.shared.schemas import (
    Accession,
    Contract,
    EvidenceSource,
    Residue,
    Sha256,
)


class ResidueConfidence(Residue):
    plddt: Annotated[float, Field(ge=0, le=100)]


class FoldingRequest(Contract):
    uniprot_id: Accession | None = None
    sequence: Annotated[str, Field(pattern=r"^[ACDEFGHIKLMNPQRSTVWY]+$")] | None = None
    ligand_smiles: str | None = None
    seed: int = 42

    @model_validator(mode="after")
    def check_target(self) -> Self:
        if (self.uniprot_id is None) == (self.sequence is None):
            raise ValueError("provide exactly one target accession or sequence")
        return self


class Affinity(Contract):
    value: float
    endpoint: str
    units: str


class FoldingResult(Contract):
    cif: Path
    cif_sha256: Sha256
    per_residue: list[ResidueConfidence]
    pae: Path | None = None
    annotations: Path | None = None
    ptm: Annotated[float, Field(ge=0, le=1)] | None = None
    iptm: Annotated[float, Field(ge=0, le=1)] | None = None
    affinity: Affinity | None = None
    provider: str
    version: str
    license_ref: str
    source: EvidenceSource


class FoldingBackend(Protocol):
    def fetch_or_fold(self, request: FoldingRequest) -> FoldingResult: ...
