from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter_ns
from typing import Protocol
from uuid import uuid4

from rdkit import rdBase
from rdkit.Chem.rdchem import Mol

from workbench.chemistry.descriptors import calculate_qed
from workbench.chemistry.validation import parse_smiles
from workbench.dossier import build_dossier
from workbench.shared.audit import inventory, json_bytes, source_provenance, stage_run
from workbench.shared.schemas import (
    CandidateOutcome,
    Contract,
    DescriptorValues,
    Dossier,
    MoleculeIdentity,
    RunConfig,
    RunManifest,
    RunRequest,
    StageResult,
    Status,
)


@dataclass(frozen=True)
class ChemistryProviders:
    parse: Callable[[str], tuple[str, Mol] | None]
    qed: Callable[[Mol], float]
    name: str
    version: str


RDKIT = ChemistryProviders(parse_smiles, calculate_qed, "rdkit", rdBase.rdkitVersion)


class TraceEvent(Contract):
    stage: str
    subject_id: str
    provider: str
    status: Status
    elapsed_ns: int
    input_ref: str
    output_ref: str


def evaluate(
    request: RunRequest, config: RunConfig, providers: ChemistryProviders
) -> tuple[Dossier, list[TraceEvent]]:
    seen: dict[str, str] = {}
    outcomes: list[CandidateOutcome] = []
    trace: list[TraceEvent] = []
    for index, candidate in enumerate(request.candidates):
        started = perf_counter_ns()
        parsed = providers.parse(candidate.smiles)
        status: Status = "OK"
        identity = None
        duplicate_of = None
        rejection_reasons = []
        if parsed is None:
            status = "REJECTED"
            rejection_reasons = ["INVALID_SMILES"]
        else:
            canonical, _ = parsed
            identity = MoleculeIdentity(canonical_smiles=canonical)
            if canonical in seen:
                status = "DUPLICATE"
                duplicate_of = seen[canonical]
            else:
                seen[canonical] = candidate.id

        validation = StageResult[MoleculeIdentity](
            stage="validate_smiles",
            subject_id=candidate.id,
            status=status,
            payload=identity,
            rejection_reasons=rejection_reasons,
            duplicate_of=duplicate_of,
            provider=providers.name,
            evidence_source="computed",
        )

        validation_ref = f"dossier.json#/candidate_outcomes/{index}/validation"
        trace.append(
            TraceEvent(
                stage=validation.stage,
                subject_id=candidate.id,
                provider=providers.name,
                status=validation.status,
                elapsed_ns=perf_counter_ns() - started,
                input_ref=f"input.json#/candidates/{index}",
                output_ref=validation_ref,
            )
        )

        started = perf_counter_ns()
        if parsed is not None and validation.status == "OK":
            qed = providers.qed(parsed[1])
            descriptors = StageResult[DescriptorValues](
                stage="qed",
                subject_id=candidate.id,
                status="OK",
                payload=DescriptorValues(qed=qed),
                provider=providers.name,
                evidence_source="computed",
            )
            exclusion = None
        else:
            exclusion = "DUPLICATE_SMILES" if parsed is not None else "INVALID_SMILES"
            descriptors = StageResult[DescriptorValues](
                stage="qed",
                subject_id=candidate.id,
                status="SKIPPED",
                reason_codes=[exclusion],
                provider=providers.name,
                evidence_source="computed",
            )
        trace.append(
            TraceEvent(
                stage=descriptors.stage,
                subject_id=candidate.id,
                provider=providers.name,
                status=descriptors.status,
                elapsed_ns=perf_counter_ns() - started,
                input_ref=validation_ref,
                output_ref=f"dossier.json#/candidate_outcomes/{index}/descriptors",
            )
        )
        outcomes.append(
            CandidateOutcome(
                id=candidate.id,
                smiles=candidate.smiles,
                validation=validation,
                descriptors=descriptors,
                ranking_exclusion=exclusion,
            )
        )
    return build_dossier(request.target, config, outcomes), trace


class RunExtension(Protocol):
    versions: dict[str, str]
    asset_hashes: dict[str, str]
    limits: dict[str, int | float]

    def enrich(
        self, dossier: Dossier, request: RunRequest, staging: Path, trace: list[TraceEvent],
    ) -> None: ...


def run(
    request: RunRequest,
    providers: ChemistryProviders,
    output_dir: Path,
    *,
    raw_input: bytes | None = None,
    extension: RunExtension | None = None,
) -> RunManifest:
    started = datetime.now(UTC)
    if raw_input is not None and RunRequest.model_validate_json(raw_input) != request:
        raise ValueError("raw input does not match run request")

    if request.cpu is not None and extension is None:
        raise ValueError("CPU stage selection requires a configured workbench")
    config = RunConfig(
        seed=request.seed, cpu=request.cpu,
        supervisor_limits=extension.limits if extension else {},
    )
    with stage_run(output_dir) as staging:
        dossier, trace = evaluate(request, config, providers)
        if extension is not None:
            extension.enrich(dossier, request, staging, trace)
            config.ranking_policy = dossier.ranking_policy
        (staging / "input.json").write_bytes(
            json_bytes(request) if raw_input is None else raw_input
        )
        (staging / "config.json").write_bytes(json_bytes(config))
        (staging / "dossier.json").write_bytes(json_bytes(dossier))
        (staging / "trace.jsonl").write_bytes(b"".join(json_bytes(event) for event in trace))

        artifacts = inventory(staging)
        revision, lock_hash = source_provenance()
        manifest = RunManifest(
            run_id=str(uuid4()),
            started_at_utc=started.isoformat(),
            completed_at_utc=datetime.now(UTC).isoformat(),
            input_sha256=artifacts["input.json"].sha256,
            config_sha256=artifacts["config.json"].sha256,
            code_revision=revision,
            dependency_lock_sha256=lock_hash,
            seeds={"request": request.seed},
            provider_versions={providers.name: providers.version, **(extension.versions if extension else {})},
            input_asset_hashes=extension.asset_hashes if extension else {},
            artifacts=artifacts,
        )
        (staging / "manifest.json").write_bytes(json_bytes(manifest))
    return manifest
