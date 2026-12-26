import argparse
import os
from html import escape
from pathlib import Path
from urllib.parse import quote

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from workbench.shared.audit import verify_run
from workbench.shared.schemas import CandidateOutcome, Dossier, RunManifest

STATIC = Path(__file__).with_name("static")


def page(title: str, content: str) -> HTMLResponse:
    return HTMLResponse(f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)} · Discovery workbench</title>
<link rel="stylesheet" href="/static/workbench.css">
<script defer src="/static/3Dmol-min.js"></script><script defer src="/static/viewer.js"></script>
</head><body><header><a href="/">Discovery workbench</a></header><main>{content}</main></body></html>""")


def run_directory(root: Path, run: str) -> tuple[Path, Dossier, RunManifest]:
    if not run or Path(run).name != run or run.startswith("."):
        raise HTTPException(404, "Unknown run")
    directory = root / run
    try:
        manifest = verify_run(directory)
        dossier = Dossier.model_validate_json((directory / "dossier.json").read_bytes())
    except (OSError, ValueError) as error:
        raise HTTPException(404, "Run is missing or failed verification") from error
    return directory, dossier, manifest


def display_artifacts(dossier: Dossier) -> tuple[str | None, str | None, list[str]]:
    structure = dossier.target_evidence.get("structure")
    cif = structure.payload.get("artifact") if structure and structure.payload else None
    accept = [
        row.evidence["docking"].payload for row in dossier.candidate_outcomes
        if "docking" in row.evidence and row.evidence["docking"].status == "OK"
    ]
    receptor = next(
        (payload["receptor_artifact"] for payload in accept
         if payload and isinstance(payload.get("receptor_artifact"), str)),
        None,
    )
    poses = [
        pose for payload in accept if payload and payload.get("receptor_artifact") == receptor
        and isinstance(pose := payload.get("pose_artifact"), str)
    ]
    return cif if isinstance(cif, str) else None, receptor if isinstance(receptor, str) else None, poses


def candidate_row(row: CandidateOutcome, ranks: dict[str, int]) -> str:
    qed = row.descriptors.payload.qed if row.descriptors.payload else None
    potency = row.evidence.get("qsar")
    payload = potency.payload if potency else None
    estimates = "—"
    sa = "—"
    if payload is not None:
        p, lo, hi = (payload.get(key) for key in ("pic50", "lower", "upper"))
        if isinstance(p, float) and isinstance(lo, float) and isinstance(hi, float):
            estimates = f"{p:.2f} [{lo:.2f}, {hi:.2f}]"
        props = payload.get("properties")
        if isinstance(props, dict) and isinstance(score := props.get("sa_score"), float):
            sa = f"{score:.2f}"
    details: list[str] = [row.validation.status, *row.validation.rejection_reasons]
    details.extend(row.validation.reason_codes + row.validation.warnings)
    if row.validation.duplicate_of:
        details.append(f"Same as {row.validation.duplicate_of}")
    for result in row.evidence.values():
        details.extend(result.rejection_reasons + result.reason_codes + result.warnings)
    if row.ranking_exclusion:
        details.append(row.ranking_exclusion)
    fields = [
        str(ranks.get(row.id, "—")), row.id, row.smiles, str(row.pareto_front or "—"),
        f"{qed:.3f}" if qed is not None else "—", estimates, sa, " · ".join(dict.fromkeys(details)),
    ]
    return "<tr>" + "".join(f"<td>{escape(field)}</td>" for field in fields) + "</tr>"


def create_app(root: Path) -> FastAPI:
    app = FastAPI(title="Discovery workbench")
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/", response_class=HTMLResponse)
    def list_runs() -> HTMLResponse:
        names = sorted(
            path.name for path in root.iterdir() if not path.name.startswith(".")
            and not path.is_symlink() and (path / "manifest.json").is_file()
        ) if root.is_dir() else []
        links = "".join(f'<li><a href="/runs/{quote(name, safe="")}">{escape(name)}</a></li>' for name in names)
        return page("Runs", f"<h1>Completed runs</h1>{'<ul>' + links + '</ul>' if links else '<p>No runs yet.</p>'}")

    @app.get("/runs/{run}", response_class=HTMLResponse)
    def show_run(run: str) -> HTMLResponse:
        _, dossier, _ = run_directory(root, run)
        cif, receptor, poses = display_artifacts(dossier)
        prefix = f"/runs/{quote(run, safe='')}/files"
        structure = (
            f'<figure><figcaption>AlphaFold DB structure · pLDDT</figcaption>'
            f'<div class="viewer" data-model="{prefix}/{quote(cif)}" data-format="cif"></div>'
            '<div class="legend">Low confidence <span></span> High confidence</div></figure>'
            if cif else "<p>No predicted structure is available.</p>"
        )
        complex_view = (
            '<figure><figcaption>Experimental receptor and accepted poses</figcaption>'
            f'<div class="viewer" data-model="{prefix}/{quote(receptor)}" data-format="pdb" '
            f'data-poses="{escape(" ".join(f"{prefix}/{quote(pose)}" for pose in poses), quote=True)}"></div></figure>'
            if receptor and poses else ""
        )
        ranks = {candidate: index for index, candidate in enumerate(dossier.ranked_ids, 1)}
        rows = "".join(candidate_row(row, ranks) for row in dossier.candidate_outcomes)
        limits = "".join(f"<p>{escape(line)}</p>" for line in dossier.limitations)
        return page(run, f"""<div class="heading"><div><h1>{escape(run)}</h1>
<p>{escape(dossier.target.uniprot_id)} · {escape(dossier.ranking_policy.replace("_", " "))}</p></div>
<a class="download" href="{prefix}/manifest.json" download>Download manifest</a></div>
<section class="structures">{structure}{complex_view}</section>
<section><h2>Candidates</h2>
{f"<p>Missing evidence · {escape(', '.join(dossier.missing_evidence))}</p>" if dossier.missing_evidence else ""}
{limits}<div class="table-scroll"><table><thead><tr><th>Rank</th><th>Candidate</th><th>SMILES</th>
<th>Pareto front</th><th>QED</th><th>Predicted pIC50 [interval]</th><th>SA-Score</th><th>Outcome</th>
</tr></thead><tbody>{rows}</tbody></table></div></section>""")

    @app.get("/runs/{run}/files/{artifact:path}", response_model=None)
    def artifact_file(run: str, artifact: str) -> FileResponse:
        directory, dossier, manifest = run_directory(root, run)
        if artifact == "manifest.json":
            return FileResponse(directory / artifact, filename="manifest.json", media_type="application/json")
        cif, receptor, poses = display_artifacts(dossier)
        if artifact not in {cif, receptor, *poses} or artifact not in manifest.artifacts:
            raise HTTPException(404, "Artifact is unavailable")
        return FileResponse(directory / artifact, media_type="text/plain")

    return app


app = create_app(Path(os.environ.get("WORKBENCH_RUNS", "runs")))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run(create_app(args.runs), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
