# Agentic drug discovery workbench

Run a local EGFR screening workflow with structure confidence checks, QSAR intervals, docking QC and an auditable candidate dossier.

```mermaid
flowchart LR
    CLI[CLI or offline supervisor] --> Pipeline[Validation and ranking]
    MCP[MCP tools] --> Providers[Structure, QSAR, docking and route evidence]
    Pipeline --> Providers
    Pipeline --> Run[Verified run directory]
    Run --> Viewer[Browser viewer]
```

## Run the offline CPU demo

Use Python 3.11 or newer and uv. Install dependencies from the registry once. The example then runs on local files without API keys or GPU access.

```bash
uv sync --locked --extra cpu
uv run --no-sync workbench run --offline --input evals/fixtures/egfr_run.json --out runs/egfr
uv run --no-sync workbench verify runs/egfr
uv run --no-sync python -m workbench.ui.app --runs runs
```

Open `http://127.0.0.1:8000/runs/egfr`. The ranking contains erlotinib. The dossier also records a duplicate,
an invalid SMILES, an out-of-domain candidate and a failed pose. The AlphaFold prediction and the experimental 1M17 receptor
are displayed separately. Accepted poses are drawn in the 1M17 frame.

For the smaller descriptor-only demo, sync without extras and run the CLI using `evals/fixtures/demo.json`.
It ranks `d` ahead of `a` by QED, links duplicate `b` to `a`, and rejects `c`. Both workflows require a fresh output directory.
A completed run may have an empty ranking. Exit code 2 indicates invalid input and 1 indicates an execution or verification failure.

| Run file | Contents |
| --- | --- |
| `input.json` | Submitted JSON bytes from the CLI, or selected proposals from the supervisor |
| `config.json` | Effective stages, seed, ranking policy and supervisor limits |
| `dossier.json` | Ordered candidate outcomes, evidence, exclusions and ranks |
| `trace.jsonl` | Stage calls, status and timing |
| `artifacts/` | Structure, accepted and rejected poses, and supervisor summary where applicable |
| `manifest.json` | Provenance, provider versions, fixture hashes and SHA-256 inventory |

Verification checks file presence, size and digest. Keep a trusted copy of the manifest for independent tamper detection.

## Supervisor, MCP and Docker

```bash
uv run --no-sync workbench supervise --input evals/fixtures/egfr_run.json --out runs/agent
uv run --no-sync python -m workbench.mcp_server.server --input evals/fixtures/egfr_run.json --runs runs
docker compose up --build -d
```

MCP uses stdio and exposes seven tools. Scope access to the configured target and run directory. The supervisor uses fixed proposals and supports iteration, tool-call, batch-size and wall-time limits. It checks elapsed time between in-process steps and bounds Vina in a subprocess. Compose publishes the viewer on loopback port 8000 by default and mounts completed runs read-only. Copy `.env.example` to `.env` to override the run directory or port.

The fixture selects pose replay. For CPU redocking, install `--extra dock` alongside `--extra cpu` and create a copy of the fixture
in the same directory with `"docking_mode": "vina"`. Vina needs the prepared receptor, explicit box, valid ligand and seed.
A score in kcal/mol is docking evidence. The potency ranking uses in-domain predicted pIC50, QED and SA-Score as Pareto objectives.

## Development and release checks

```bash
uv run --no-sync ruff check .
uv run --no-sync mypy src/workbench
uv run --no-sync pytest -q --disable-socket
uv run --no-sync python -m evals.benchmark_egfr --offline
uv run --no-sync python -m evals.eval_agents --offline
```

The release smoke job installs the browser and docking extras, executes real CPU Vina, checks MCP over stdio, and opens the verified
results in Chromium using Docker Compose. To run it locally, install `--group release --extra dock` alongside `--extra cpu`,
provision Chromium with `uv run --no-sync playwright install --with-deps chromium`, then run
`docker compose config --quiet`, `docker compose build` and `uv run --no-sync pytest -q tests/integration`.

### Frozen benchmark baseline

| Metric | Result |
| --- | --- |
| Scaffold-separated train, calibration and test molecules | 413 / 113 / 166 |
| Mean absolute pIC50 error | 0.598 |
| Empirical interval coverage at 90% nominal | 89.8% |
| Mean interval width | 2.670 pIC50 |
| Active/inactive ROC-AUC and EF at 5% | 0.980 / 1.091 across 84 held-out labels |

Results use the pinned ChEMBL subset on x86-64. The active/inactive task uses measured low-activity decoys and has 77 actives among 84
labels, so its enrichment ceiling is low. Both evaluations use a limited historical sample. They support software and dataset
checks. Applying the ranking to a prospective series requires fresh validation. Predicted intervals can shift under scaffold shift.
Lipinski, QED, SA-Score and PAINS are property filters. BRICS fragments and SA-Score provide heuristic retrosynthesis evidence.

## Sources and licenses

The repository code is MIT. The [EGFR fixture provenance](evals/fixtures/egfr/PROVENANCE.md) lists the separate data and model terms,
references and checksums. The bundled [3Dmol.js](https://3dmol.org/) 2.5.3 build is BSD-3-Clause and ships with upstream and
third-party notices in `src/workbench/ui/static/`. Provider and weight terms apply to optional external installations.

See the [implementation plan](plan/agentic-drug-discovery-spec-and-implementation-plan.md) for contracts and milestone scope.
