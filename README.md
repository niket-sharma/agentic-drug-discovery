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

## Optional providers and research

### Live data and design

The live AlphaFold DB adapter resolves versioned artifact URLs from metadata. Omit `--live` to retrieve the same prediction from the verified local cache.

```bash
uv run --no-sync python -m workbench.extensions fetch-structure P00533 --cache data/afdb --live
uv run --no-sync python -m workbench.extensions fetch-structure P00533 --cache data/afdb
uv run --no-sync python -m workbench.extensions propose --input evals/fixtures/egfr_run.json \
  --out evals/fixtures/egfr-replay.json --limit 5
uv run --no-sync workbench supervise --input evals/fixtures/egfr-replay.json --out runs/analog
```

The proposal command accepts an optional OpenAI-compatible chat-completions HTTPS URL through `--endpoint` and a model identifier
through `--model`. Supply the key as `WORKBENCH_LLM_KEY`. The adapter sends the target accession and seed molecules to that endpoint.
It checks the response with RDKit and writes a local request for offline replay through the same validation and ranking gates.
For redacted telemetry, install `--extra telemetry`, configure an OTLP HTTP endpoint and credentials through the standard
`OTEL_EXPORTER_OTLP_*` variables, then pass `--trace-otlp` to the live proposal command. This supports an OTLP collector or
a compatible Langfuse ingestion endpoint. Exported proposal spans carry request status and counts. Offline runs use local JSONL.

To search actual retrosynthetic routes, install AiZynthFinder in a compatible local environment and provide reviewed model,
stock and policy files. Run `python -m workbench.extensions route 'CCO' --config planner.yml --stock STOCK --policy POLICY`.
The command records the planner version, selected stocks and policies, and configuration digest.

### Folding workers

The optional Linux worker supports Boltz-2, OpenFold3 and an explicit academic AlphaFold 3 adapter through provider-native inputs.
For each installed provider, set the executable and any prefix arguments, provider version, checkpoint digest, license reference,
and any trusted provider-specific flags. This is an operator configuration file. Job clients supply only a sequence, ligand and seed.

```json
{
  "providers": {
    "boltz2": {
      "executable": "boltz",
      "version": "your-installed-version",
      "weight_sha256": "replace-with-the-reviewed-checkpoint-sha256",
      "license_ref": "replace-with-the-review-reference",
      "flags": ["--checkpoint", "/weights/boltz2_conf.ckpt"],
      "weights_path": "/weights/boltz2_conf.ckpt"
    }
  }
}
```

For Boltz-2, stage both the structure and affinity checkpoints and use the corresponding flags for the installed release.
For OpenFold3, use `run_openfold` and provision its checkpoint and chemistry assets. For AF3, configure the Python executable with
`run_alphafold.py` as a prefix argument and supply the model directory. Enable `allow_academic` only for authorized non-commercial
AF3 use. Review terms for each combination of code, weights and model assets before distribution.
See the provider input and runtime documentation for [Boltz-2](https://github.com/jwohlwend/boltz/blob/main/docs/prediction.md),
[OpenFold3](https://openfold-3.readthedocs.io/en/latest/inference.html) and
[AlphaFold 3](https://github.com/google-deepmind/alphafold3/blob/main/docs/input.md).

```bash
uv run --no-sync python -m workbench.folding_jobs.server --config worker.json --spool runs/folding-jobs
```

Submit JSON such as `{"backend":"boltz2","request":{"sequence":"AAA","ligand_smiles":"CCO","seed":42}}` to `POST /jobs`.
Poll `GET /jobs/{id}` or cancel with `DELETE /jobs/{id}`. The worker keeps durable terminal state and verifies artifacts
before serving an accepted CIF through `GET /jobs/{id}/structure`. The result endpoint retains confidence and affinity metadata.
A restart marks incomplete jobs as interrupted. The queue limits pending jobs and simultaneous inference. Each job reports
elapsed time and sampled device-wide GPU memory when available. Tune sequence length, concurrency and timeouts against the deployed model.

An isolated GPU Compose profile is available in `docker-compose.gpu.yml`. Provide an image containing this Python package and the
selected vendor runtime as `WORKBENCH_GPU_IMAGE`, along with a worker configuration containing a `bearer_token` and a reviewed
local weight mount. Run `docker compose -f docker-compose.yml -f docker-compose.gpu.yml --profile gpu up folding`.
For MCP co-fold submissions, start MCP with `--folding-url` and `--folding-sequence` and set `WORKBENCH_FOLDING_TOKEN`
when the worker uses authentication.

The bundled conformance tests use a stand-in executable for job lifecycle and provider formats. Native GPU inference requires the
selected runtime, checkpoints and vendor assets. Run a native smoke job before deploying each configured provider. The CPU image
runs independently of those assets. Install `--extra research` to exercise the PyTorch shape, mask and gradient tests.
