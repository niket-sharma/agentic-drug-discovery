from collections.abc import Callable
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path
from time import monotonic, perf_counter_ns
from typing import Literal

from pydantic import BaseModel, JsonValue
from rdkit.Chem.rdchem import Mol

from workbench.admet_qsar.admet_filters import Properties, property_filters
from workbench.admet_qsar.model import Prediction, QSARModel
from workbench.chemistry.validation import parse_smiles
from workbench.docking_qc.posebusters_gate import PoseAssessment, check_pose
from workbench.docking_qc.vina_runner import DockBox, dock
from workbench.dossier import pareto_rank
from workbench.pipeline import TraceEvent
from workbench.protein_folding.backends.afdb_api import FixtureAlphaFold
from workbench.protein_folding.backends.base import FoldingRequest
from workbench.protein_folding.confidence_qc import (
    ConfidenceQC,
    check_confidence,
    hotspots,
)
from workbench.retrosynthesis.planner import estimate
from workbench.shared.audit import digest_file
from workbench.shared.schemas import (
    CpuOptions,
    CpuStage,
    Dossier,
    EvidenceSource,
    Residue,
    RunRequest,
    StageResult,
    Status,
)

Evidence = StageResult[dict[str, JsonValue]]


def local_path(root: Path, relative: str) -> Path:
    path = root / relative
    if Path(relative).is_absolute() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("fixture path must stay within the request directory")
    return path


def evidence(
    stage: str, subject: str, provider: str, source: EvidenceSource, payload: BaseModel | None,
    status: Status = "OK", reasons: list[str] | None = None,
) -> Evidence:
    return Evidence(
        stage=stage, subject_id=subject, provider=provider, evidence_source=source,
        payload=payload.model_dump(mode="json") if payload is not None else None, status=status,
        rejection_reasons=(reasons or []) if status == "REJECTED" else [],
        reason_codes=(reasons or []) if status in {"ERROR", "SKIPPED"} else [],
    )


@dataclass
class ExecutionBudget:
    remaining: int
    deadline: float
    stop_reason: str | None = None

    def take(self) -> bool:
        if monotonic() >= self.deadline:
            self.stop_reason = "WALL_TIME_LIMIT"
        elif self.remaining <= 0:
            self.stop_reason = "TOOL_CALL_LIMIT"
        else:
            self.remaining -= 1
            return True
        return False


@dataclass
class CpuWorkbench:
    root: Path
    options: CpuOptions
    budget: ExecutionBudget | None = None
    limits: dict[str, int | float] = field(default_factory=dict)
    versions: dict[str, str] = field(default_factory=dict)
    asset_hashes: dict[str, str] = field(default_factory=dict)
    _model: QSARModel | None = field(default=None, init=False, repr=False)
    _structure_cache: dict[str, tuple[Evidence, ConfidenceQC, Path]] = field(default_factory=dict, init=False)
    cache_hits: int = field(default=0, init=False)

    @property
    def bundle(self) -> Path:
        return local_path(self.root, self.options.bundle)

    def use(self, path: Path) -> Path:
        path = local_path(self.root, str(path.relative_to(self.root)))
        self.asset_hashes[path.relative_to(self.root).as_posix()] = digest_file(path)
        return path

    def structure(
        self, accession: str, pocket: list[Residue] | None = None,
    ) -> tuple[Evidence, ConfidenceQC, Path]:
        selected = self.options.pocket if pocket is None else pocket
        key = accession + repr(selected)
        if key in self._structure_cache:
            self.cache_hits += 1
            return self._structure_cache[key]
        for name in ("metadata.json", "prediction.cif", "pae.json.gz", "variants.csv.gz"):
            path = local_path(self.bundle, name)
            if path.is_file():
                self.use(path)
        result = FixtureAlphaFold(self.bundle).fetch_or_fold(FoldingRequest(uniprot_id=accession))
        self.versions[result.provider] = result.version
        qc = check_confidence(result, selected)
        stage = evidence(
            "structure", accession, result.provider, result.source, qc,
            "REJECTED" if qc.reasons else "OK" if qc.pocket_evaluated else "SKIPPED",
            qc.reasons or (["NO_POCKET"] if not qc.pocket_evaluated else []),
        )
        assert stage.payload is not None
        stage.payload.update({"cif_sha256": result.cif_sha256, "license_ref": result.license_ref,
                              "version": result.version})
        self._structure_cache[key] = (stage, qc, result.cif)
        return stage, qc, result.cif

    def variants(self, accession: str, top_k: int) -> list[dict[str, JsonValue]]:
        result = FixtureAlphaFold(self.bundle).fetch_or_fold(FoldingRequest(uniprot_id=accession))
        if result.annotations is None:
            return []
        return [row.model_dump(mode="json") for row in hotspots(self.use(result.annotations), top_k)]

    def predict(self, accession: str, mol: Mol, qed: float | None = None) -> tuple[Prediction, Properties]:
        if self._model is None:
            if self.options.model_sha256 is None:
                raise ValueError("QSAR model digest unavailable")
            self._model = QSARModel.load(self.use(self.bundle / "qsar.json"), self.options.model_sha256)
        if self._model.bundle.target_id != accession:
            raise ValueError("QSAR model does not match the requested target")
        self.versions["xgboost_training"] = self._model.bundle.xgboost_version
        self.versions["xgboost_inference"] = version("xgboost-cpu")
        self.asset_hashes["qsar_training_dataset"] = self._model.bundle.dataset_sha256
        return self._model.predict(mol), property_filters(mol, qed)

    def pose(
        self, accession: str, canonical: str, subject: str, seed: int, directory: Path, index: int,
        mode: Literal["fixture", "vina"] | None = None,
    ) -> Evidence:
        mode = mode or self.options.docking_mode
        filename = f"pose-{index}.sdf"
        file = directory / filename
        score = None
        if mode == "fixture":
            relative = self.options.poses.get(subject)
            if relative is None:
                return evidence("docking", subject, "posebusters", "fixture", None, "SKIPPED", ["POSE_UNAVAILABLE"])
            file.write_bytes(self.use(local_path(self.bundle, relative)).read_bytes())
        receptor = self.use(self.bundle / "receptor.pdb")
        if mode == "vina":
            center, size = self.options.box_center, self.options.box_size
            timeout = 90.0 if self.budget is None else max(0.01, self.budget.deadline - monotonic())
            box = DockBox.model_validate({"center": tuple(center), "size": tuple(size), "timeout": min(90.0, timeout)})
            result = dock(receptor, self.use(self.bundle / "receptor.pdbqt"), canonical, accession, box, seed)
            self.versions["vina"] = result.version
            score = result.score
            file.write_text(result.sdf)
            (directory / f"pose-{index}.pdbqt").write_text(result.pdbqt)
        (directory / "receptor.pdb").write_bytes(receptor.read_bytes())
        failed = check_pose(file, receptor, canonical)
        self.versions["posebusters"] = version("posebusters")
        data = PoseAssessment(
            failed_checks=failed, protocol=mode, score_kcal_mol=score,
            pose_artifact=f"artifacts/{filename}", receptor_artifact="artifacts/receptor.pdb",
        )
        return evidence("docking", subject, "posebusters", "fixture" if mode == "fixture" else "computed",
                        data, "REJECTED" if failed else "OK", failed)

    def _call(
        self, stage: CpuStage, subject: str, trace: list[TraceEvent], ref: str,
        target: str, function: Callable[[], Evidence],
    ) -> Evidence:
        started = perf_counter_ns()
        if self.budget is not None and not self.budget.take():
            result = evidence(stage, subject, "supervisor", "computed", None, "SKIPPED",
                              [self.budget.stop_reason or "BUDGET_EXHAUSTED"])
        else:
            try:
                result = function()
            except (OSError, ValueError, RuntimeError, ImportError, KeyError) as error:
                if stage in self.options.required:
                    raise RuntimeError(f"required {stage} failed for {subject}: {error}") from error
                result = evidence(stage, subject, stage, "computed", None, "SKIPPED", ["PROVIDER_UNAVAILABLE"])
        trace.append(TraceEvent(
            stage=stage, subject_id=subject, provider=result.provider, status=result.status,
            elapsed_ns=perf_counter_ns() - started, input_ref=ref, output_ref=target,
        ))
        return result

    def enrich(self, dossier: Dossier, request: RunRequest, staging: Path, trace: list[TraceEvent]) -> None:
        directory = staging / "artifacts"
        directory.mkdir()
        stages = set(self.options.stages)
        accession = dossier.target.uniprot_id
        if "structure" in stages:
            def structure_result() -> Evidence:
                stage, _, cif = self.structure(accession)
                (directory / "prediction.cif").write_bytes(cif.read_bytes())
                stage = stage.model_copy(deep=True)
                assert stage.payload is not None
                stage.payload["artifact"] = "artifacts/prediction.cif"
                return stage

            dossier.target_evidence["structure"] = self._call(
                "structure", accession, trace, "input.json#/target",
                "dossier.json#/target_evidence/structure", structure_result,
            )
        scores: dict[str, tuple[float, float, float]] = {}
        for idx, outcome in enumerate(dossier.candidate_outcomes):
            if outcome.validation.status != "OK" or outcome.validation.payload is None:
                continue
            canonical = outcome.validation.payload.canonical_smiles
            parsed = parse_smiles(canonical)
            assert parsed is not None and outcome.descriptors.payload is not None
            mol, qed = parsed[1], outcome.descriptors.payload.qed
            values: Properties | None = None
            prediction: Prediction | None = None

            def qsar_result() -> Evidence:
                nonlocal values, prediction
                prediction, values = self.predict(accession, mol, qed)
                status: Status = "OK" if prediction.in_domain else "REJECTED"
                result = evidence("qsar", outcome.id, "xgboost", "computed", prediction, status, ["OUT_OF_DOMAIN"])
                assert result.payload is not None
                result.payload["properties"] = values.model_dump(mode="json")
                return result

            calls: dict[CpuStage, Callable[[], Evidence]] = {
                "qsar": qsar_result,
                "docking": lambda: self.pose(accession, canonical, outcome.id, request.seed, directory, idx),
                "retrosynthesis": lambda: evidence(
                    "retrosynthesis", outcome.id, "rdkit_brics", "computed",
                    estimate(mol, values.sa_score if values else None),
                ),
            }
            for stage in ("qsar", "docking", "retrosynthesis"):
                if stage in stages:
                    outcome.evidence[stage] = self._call(
                        stage, outcome.id, trace, f"input.json#/candidates/{idx}",
                        f"dossier.json#/candidate_outcomes/{idx}/evidence/{stage}", calls[stage],
                    )
            if self.options.required or "qsar" in stages:
                all_evidence = {**dossier.target_evidence, **outcome.evidence}
                failures = [
                    name for name in self.options.required
                    if name not in all_evidence or all_evidence[name].status != "OK"
                ]
                if failures:
                    outcome.ranking_exclusion = "REQUIRED_QC:" + ",".join(failures)
                elif "qsar" in stages:
                    if prediction is None or values is None or not prediction.in_domain:
                        outcome.ranking_exclusion = "POTENCY_EVIDENCE_UNAVAILABLE"
                    else:
                        scores[outcome.id] = (prediction.pic50, qed, -values.sa_score)
        if "qsar" in stages:
            dossier.ranking_policy = "potency_pareto"
            fronts = pareto_rank(scores)
            positions = {candidate: i for i, batch in enumerate(fronts, 1) for candidate in batch}
            dossier.ranked_ids = [candidate for batch in fronts for candidate in batch]
            for outcome in dossier.candidate_outcomes:
                outcome.pareto_front = positions.get(outcome.id)
            dossier.limitations = [
                "Potency is a model prediction. QED and SA-Score are computational properties.",
                "Historical assay heterogeneity and scaffold shift can affect interval coverage.",
            ]
        else:
            allowed = {row.id for row in dossier.candidate_outcomes if row.ranking_exclusion is None}
            dossier.ranked_ids = [candidate for candidate in dossier.ranked_ids if candidate in allowed]
        available = {
            name for name, result in dossier.target_evidence.items() if result.payload is not None
        } | {
            name for row in dossier.candidate_outcomes for name, result in row.evidence.items()
            if result.payload is not None
        }
        names = {"structure": "target_structure", "qsar": "potency",
                 "docking": "docking", "retrosynthesis": "retrosynthesis"}
        dossier.missing_evidence = ["admet"] + [label for name, label in names.items() if name not in available]
        dossier.evidence_refs.extend(sorted(path.relative_to(staging).as_posix() for path in directory.iterdir()))
        if self.budget is not None:
            dossier.stop_reason = self.budget.stop_reason
