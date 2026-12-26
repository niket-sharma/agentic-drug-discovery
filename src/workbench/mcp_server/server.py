import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, Literal

import httpx
from mcp.server.fastmcp import FastMCP
from pydantic import Field, JsonValue

from workbench.chemistry.validation import parse_smiles
from workbench.cpu import CpuWorkbench, local_path
from workbench.folding_jobs.adapters import Backend, FoldingJob
from workbench.protein_folding.backends.base import FoldingRequest
from workbench.retrosynthesis.planner import estimate
from workbench.shared.audit import verify_run
from workbench.shared.schemas import Accession, Dossier, Residue, RunRequest


def create_server(
    request: RunRequest,
    fixture_root: Path,
    runs: Path,
    *,
    folding_url: str | None = None,
    sequence: str | None = None,
    folding_token: str | None = None,
) -> FastMCP:
    if request.cpu is None:
        raise ValueError("MCP requires explicit CPU stage configuration")
    server = FastMCP("agentic-drug-discovery")

    def target(uniprot_id: str) -> CpuWorkbench:
        if uniprot_id != request.target.uniprot_id:
            raise ValueError("target is outside the configured workspace")
        assert request.cpu is not None
        return CpuWorkbench(fixture_root, request.cpu)

    @server.tool()
    def validate_and_canonicalize_smiles(smiles: str) -> dict[str, JsonValue]:
        """Sanitize a SMILES and return canonical isomeric SMILES."""
        parsed = parse_smiles(smiles)
        if parsed is None:
            return {"status": "REJECTED", "rejection_reasons": ["INVALID_SMILES"]}
        return {"status": "OK", "canonical_smiles": parsed[0]}

    @server.tool()
    def analyze_target_structure(
        uniprot_id: Accession,
        pocket_residues: list[Residue] | None = None,
    ) -> dict[str, JsonValue]:
        """Evaluate the configured structure and an optional author-numbered pocket."""
        return (
            target(uniprot_id)
            .structure(uniprot_id, pocket_residues)[0]
            .model_dump(mode="json")
        )

    @server.tool()
    def get_alphamissense_hotspots(
        uniprot_id: Accession,
        top_k: Annotated[int, Field(ge=1, le=100)] = 10,
    ) -> list[dict[str, JsonValue]]:
        """Return variants ranked by their AlphaMissense score."""
        return target(uniprot_id).variants(uniprot_id, top_k)

    @server.tool()
    def predict_qsar_and_admet(
        smiles_list: Annotated[list[str], Field(min_length=1, max_length=100)],
        target_id: Accession,
    ) -> list[dict[str, JsonValue]]:
        """Return QSAR intervals and physicochemical property filters."""
        service = target(target_id)
        rows: list[dict[str, JsonValue]] = []
        for smiles in smiles_list:
            parsed = parse_smiles(smiles)
            if parsed is None:
                rows.append(
                    {"status": "REJECTED", "rejection_reasons": ["INVALID_SMILES"]}
                )
                continue
            prediction, props = service.predict(target_id, parsed[1])
            rows.append(
                {
                    "status": "OK" if prediction.in_domain else "REJECTED",
                    "prediction": prediction.model_dump(mode="json"),
                    "properties": props.model_dump(mode="json"),
                }
            )
        return rows

    @server.tool()
    def run_cofold_or_dock(
        uniprot_id: Accession,
        ligand_smiles: str,
        backend: Literal["fixture", "vina"] | Backend,
    ) -> dict[str, JsonValue]:
        """Run the configured docking protocol and return pose QC."""
        service = target(uniprot_id)
        parsed = parse_smiles(ligand_smiles)
        if parsed is None:
            return {"status": "REJECTED", "rejection_reasons": ["INVALID_SMILES"]}
        if backend not in ("fixture", "vina"):
            if folding_url is None or sequence is None:
                return {
                    "status": "SKIPPED",
                    "reason_codes": ["FOLDING_WORKER_UNAVAILABLE"],
                }
            job = FoldingJob(
                backend=backend,
                request=FoldingRequest(
                    sequence=sequence, ligand_smiles=parsed[0], seed=request.seed
                ),
            )
            headers = (
                {"Authorization": f"Bearer {folding_token}"} if folding_token else {}
            )
            with httpx.Client(timeout=10, follow_redirects=False) as client:
                response = client.post(
                    f"{folding_url.rstrip('/')}/jobs",
                    json=job.model_dump(mode="json"),
                    headers=headers,
                )
                if response.status_code != 202:
                    raise RuntimeError(
                        f"folding worker returned HTTP {response.status_code}"
                    )
                state = response.json()
            return {"status": "QUEUED", "job_id": state["id"], "provider": backend}
        subject = "mcp-ligand"
        if backend == "fixture":
            for row in request.candidates:
                candidate = parse_smiles(row.smiles)
                if candidate is not None and candidate[0] == parsed[0]:
                    subject = row.id
                    break
        with TemporaryDirectory(prefix="workbench-mcp-") as directory:
            result = service.pose(
                uniprot_id,
                parsed[0],
                subject,
                request.seed,
                Path(directory),
                0,
                backend,
            )
            if result.payload:
                result.payload.pop("pose_artifact", None)
                result.payload.pop("receptor_artifact", None)
            return result.model_dump(mode="json")

    @server.tool()
    def plan_retrosynthesis(smiles: str) -> dict[str, JsonValue]:
        """Estimate fragment and accessibility properties."""
        parsed = parse_smiles(smiles)
        if parsed is None:
            return {"status": "REJECTED", "rejection_reasons": ["INVALID_SMILES"]}
        return estimate(parsed[1]).model_dump(mode="json")

    @server.tool()
    def generate_candidate_dossier(run_id: str) -> dict[str, JsonValue]:
        """Read a verified dossier by its directory name within the workspace."""
        if not run_id or Path(run_id).name != run_id or run_id.startswith("."):
            raise ValueError("invalid run directory name")
        directory = local_path(runs, run_id)
        verify_run(directory)
        return Dossier.model_validate_json(
            (directory / "dossier.json").read_bytes()
        ).model_dump(mode="json")

    return server


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--folding-url")
    parser.add_argument(
        "--folding-sequence",
        type=Path,
        help="plain single-letter sequence for the configured target",
    )
    args = parser.parse_args()
    request = RunRequest.model_validate_json(args.input.read_bytes())
    create_server(
        request,
        args.input.resolve().parent,
        args.runs,
        folding_url=args.folding_url,
        sequence=args.folding_sequence.read_text().strip()
        if args.folding_sequence
        else None,
        folding_token=os.environ.get("WORKBENCH_FOLDING_TOKEN"),
    ).run()


if __name__ == "__main__":
    main()
