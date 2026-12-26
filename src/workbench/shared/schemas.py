from typing import Annotated, Generic, Literal, Self, TypeVar

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StringConstraints,
    field_validator,
    model_validator,
)

Accession = Annotated[
    str,
    StringConstraints(
        pattern=(
            r"^(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|"
            r"[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})$"
        )
    ),
]
CandidateId = Annotated[str, StringConstraints(min_length=1)]
Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
VersionOne = Annotated[int, Field(ge=1, le=1)]
Status = Literal["OK", "REJECTED", "DUPLICATE", "SKIPPED", "ERROR"]
EvidenceSource = Literal["computed", "retrieved", "fixture", "simulated"]
Payload = TypeVar("Payload")


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class TargetSpec(Contract):
    uniprot_id: Accession


class Residue(Contract):
    chain: str
    position: int
    insertion: str = ""


CpuStage = Literal["structure", "qsar", "docking", "retrosynthesis"]


class CpuOptions(Contract):
    bundle: str
    stages: Annotated[list[CpuStage], Field(min_length=1)]
    required: list[CpuStage] = Field(default_factory=list)
    pocket: list[Residue] = Field(default_factory=list)
    model_sha256: Sha256 | None = None
    docking_mode: Literal["fixture", "vina"] = "fixture"
    poses: dict[str, str] = Field(default_factory=dict)
    box_center: list[float] = Field(default_factory=list)
    box_size: list[float] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_options(self) -> Self:
        if len(self.stages) != len(set(self.stages)):
            raise ValueError("stage selection must be unique")
        if not set(self.required) <= set(self.stages):
            raise ValueError("required stages must be selected")
        if "qsar" in self.stages and self.model_sha256 is None:
            raise ValueError("QSAR requires a pinned model digest")
        if "docking" in self.stages and self.docking_mode == "vina":
            if len(self.box_center) != 3 or len(self.box_size) != 3 or min(self.box_size) <= 0:
                raise ValueError("Vina requires an explicit center and positive box size")
        return self


class LigandCandidate(Contract):
    id: CandidateId
    smiles: str

    @field_validator("id")
    @classmethod
    def check_id(cls, candidate_id: str) -> str:
        if not candidate_id.strip():
            raise ValueError("candidate ID must contain a non-whitespace character")
        return candidate_id


class RunRequest(Contract):
    schema_version: VersionOne = 1
    target: TargetSpec
    seed: int = 42
    candidates: Annotated[list[LigandCandidate], Field(min_length=1)]
    cpu: CpuOptions | None = None

    @model_validator(mode="after")
    def check_unique_ids(self) -> Self:
        ids = {candidate.id for candidate in self.candidates}
        if len(ids) != len(self.candidates):
            raise ValueError("candidate IDs must be unique")
        return self


class StageResult(Contract, Generic[Payload]):
    stage: str
    subject_id: str
    status: Status
    payload: Payload | None = None
    rejection_reasons: list[str] = Field(default_factory=list)
    reason_codes: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    duplicate_of: str | None = None
    provider: str
    evidence_source: EvidenceSource

    @model_validator(mode="after")
    def check_status_details(self) -> Self:
        if self.status == "REJECTED" and not self.rejection_reasons:
            raise ValueError("a rejection requires rejection_reasons")
        if self.status == "DUPLICATE" and not self.duplicate_of:
            raise ValueError("a duplicate requires duplicate_of")
        if self.status in ("SKIPPED", "ERROR") and not self.reason_codes:
            raise ValueError("skipped and failed stages require reason_codes")
        return self


class MoleculeIdentity(Contract):
    canonical_smiles: str


class DescriptorValues(Contract):
    qed: Annotated[float, Field(ge=0, le=1)]


class CandidateOutcome(Contract):
    id: CandidateId
    smiles: str
    validation: StageResult[MoleculeIdentity]
    descriptors: StageResult[DescriptorValues]
    ranking_exclusion: str | None = None
    evidence: dict[str, StageResult[dict[str, JsonValue]]] = Field(default_factory=dict)
    pareto_front: int | None = None


class RunConfig(Contract):
    offline: Literal[True] = True
    seed: int
    ranking_policy: Literal["descriptor_only", "potency_pareto"] = "descriptor_only"
    ranking_version: Literal[1] = 1
    cpu: CpuOptions | None = None
    supervisor_limits: dict[str, int | float] = Field(default_factory=dict)


class Dossier(Contract):
    schema_version: VersionOne = 1
    target: TargetSpec
    candidate_outcomes: list[CandidateOutcome]
    ranked_ids: list[CandidateId]
    ranking_policy: Literal["descriptor_only", "potency_pareto"] = "descriptor_only"
    ranking_version: Literal[1] = 1
    evidence_refs: list[str]
    missing_evidence: list[str]
    limitations: list[str]
    target_evidence: dict[str, StageResult[dict[str, JsonValue]]] = Field(default_factory=dict)
    stop_reason: str | None = None


class Artifact(Contract):
    sha256: Sha256
    size_bytes: Annotated[int, Field(ge=0)]


class RunManifest(Contract):
    schema_version: VersionOne = 1
    run_id: str
    started_at_utc: str
    completed_at_utc: str
    input_sha256: Sha256
    config_sha256: Sha256
    code_revision: str | None
    dependency_lock_sha256: Sha256 | None
    seeds: dict[str, int]
    provider_versions: dict[str, str]
    artifacts: dict[str, Artifact]
    input_asset_hashes: dict[str, Sha256] = Field(default_factory=dict)
