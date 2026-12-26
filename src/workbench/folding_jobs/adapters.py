import json
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, SecretStr

from workbench.chemistry.validation import parse_smiles
from workbench.protein_folding.backends.base import (
    Affinity,
    FoldingRequest,
    FoldingResult,
)
from workbench.protein_folding.confidence_qc import read_confidence
from workbench.shared.audit import digest_file
from workbench.shared.schemas import Contract, Sha256

Backend = Literal["boltz2", "openfold3", "af3_academic"]


class ProviderConfig(Contract):
    executable: str
    prefix_args: list[str] = Field(default_factory=list)
    flags: list[str] = Field(default_factory=list)
    version: str
    weight_sha256: Sha256
    weights_path: Path | None = None
    license_ref: str
    timeout: Annotated[float, Field(gt=0, le=86400)] = 1800.0


class WorkerConfig(Contract):
    providers: dict[Backend, ProviderConfig]
    allow_academic: bool = False
    max_concurrent: Annotated[int, Field(ge=1, le=16)] = 1
    max_pending: Annotated[int, Field(ge=1, le=1000)] = 16
    bearer_token: SecretStr | None = None


class FoldingJob(Contract):
    backend: Backend
    request: FoldingRequest


def paths_for(directory: Path) -> tuple[Path, Path, Path]:
    return directory / "query.json", directory / "runner.yml", directory / "output"


def prepare(job: FoldingJob, config: ProviderConfig, directory: Path) -> list[str]:
    sequence = job.request.sequence
    seed = job.request.seed
    if sequence is None or not 0 <= seed < 2**32:
        raise ValueError(
            "co-folding requires an explicit sequence and a 32-bit unsigned seed"
        )
    smiles = None
    if job.request.ligand_smiles is not None:
        parsed = parse_smiles(job.request.ligand_smiles)
        if parsed is None:
            raise ValueError("invalid co-folding ligand")
        smiles = parsed[0]
    input_json, runner, output = paths_for(directory)
    output.mkdir()
    command = [config.executable, *config.prefix_args]
    backend = job.backend
    if backend == "boltz2":
        entries = [{"protein": {"id": "A", "sequence": sequence, "msa": "empty"}}]
        if smiles is not None:
            entries.append({"ligand": {"id": "B", "smiles": smiles}})
        payload: dict[str, object] = {"version": 1, "sequences": entries}
        if smiles is not None:
            payload["properties"] = [{"affinity": {"binder": "B"}}]
        source = input_json.with_suffix(".yaml")
        # JSON is valid YAML 1.2 and avoids quoting ambiguities in SMILES.
        source.write_text(json.dumps(payload))
        return [
            *command,
            "predict",
            str(source),
            "--out_dir",
            str(output),
            "--output_format",
            "mmcif",
            "--seed",
            str(seed),
            *config.flags,
        ]
    if backend == "openfold3":
        chains = [{"molecule_type": "protein", "chain_ids": "A", "sequence": sequence}]
        if smiles is not None:
            chains.append(
                {"molecule_type": "ligand", "chain_ids": "B", "smiles": smiles}
            )
        input_json.write_text(
            json.dumps({"queries": {"query": {"chains": chains, "use_msas": False}}})
        )
        runner.write_text(json.dumps({"experiment_settings": {"seeds": [seed]}}))
        return [
            *command,
            "predict",
            "--query-json",
            str(input_json),
            "--output-dir",
            str(output),
            "--runner-yaml",
            str(runner),
            *config.flags,
        ]
    entries_af3 = [
        {
            "protein": {
                "id": "A",
                "sequence": sequence,
                "unpairedMsa": "",
                "pairedMsa": "",
                "templates": [],
            }
        }
    ]
    if smiles is not None:
        entries_af3.append({"ligand": {"id": "B", "smiles": smiles}})
    input_json.write_text(
        json.dumps(
            {
                "name": "query",
                "modelSeeds": [seed],
                "sequences": entries_af3,
                "dialect": "alphafold3",
                "version": 1,
            }
        )
    )
    return [
        *command,
        f"--json_path={input_json}",
        f"--output_dir={output}",
        "--run_data_pipeline=false",
        *config.flags,
    ]


def prediction_files(backend: Backend, output: Path) -> tuple[Path, Path]:
    if backend == "boltz2":
        candidates = sorted(
            output.glob("boltz_results_query/predictions/query/query_model_0.cif")
        )
        summaries = [p.with_name("confidence_query_model_0.json") for p in candidates]
    elif backend == "openfold3":
        pairs = [
            (float(json.loads(summary.read_bytes())["sample_ranking_score"]), summary)
            for summary in output.glob("query/seed_*/*_confidences_aggregated.json")
        ]
        summaries = (
            [max(pairs, key=lambda pair: (pair[0], pair[1].name))[1]] if pairs else []
        )
        suffix = "_confidences_aggregated.json"
        candidates = [
            p.with_name(p.name.removesuffix(suffix) + "_model.cif") for p in summaries
        ]
    else:
        candidates = [output / "query" / "query_model.cif"]
        summaries = [output / "query" / "query_summary_confidences.json"]
    if len(candidates) != 1 or len(summaries) != 1:
        raise ValueError("provider did not produce exactly one selected prediction")
    cif, summary = candidates[0], summaries[0]
    for path in (cif, summary):
        if (
            not path.is_file()
            or path.is_symlink()
            or not path.resolve().is_relative_to(output)
        ):
            raise ValueError("missing or invalid provider artifact")
    return cif, summary


def collect(job: FoldingJob, config: ProviderConfig, output: Path) -> FoldingResult:
    cif, summary = prediction_files(job.backend, output)
    confidence = json.loads(summary.read_bytes())
    affinity = None
    affinity_file = cif.with_name("affinity_query.json")
    if job.backend == "boltz2" and affinity_file.is_file():
        if affinity_file.is_symlink():
            raise ValueError("invalid affinity artifact")
        estimate = json.loads(affinity_file.read_bytes())
        affinity = Affinity(
            value=estimate["affinity_pred_value"],
            endpoint="log10(IC50)",
            units="log10(µM)",
        )
    residues = read_confidence(cif)
    if job.request.sequence is not None and len(residues) != len(job.request.sequence):
        raise ValueError(
            "protein confidence mapping does not match the sequence length"
        )
    return FoldingResult(
        cif=cif,
        cif_sha256=digest_file(cif),
        per_residue=residues,
        affinity=affinity,
        ptm=confidence.get("ptm"),
        iptm=confidence.get("iptm") if job.request.ligand_smiles is not None else None,
        provider=job.backend,
        version=config.version,
        license_ref=config.license_ref,
        source="computed",
    )
