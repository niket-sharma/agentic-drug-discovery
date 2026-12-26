# Agentic drug discovery workbench

## 1. What to build first

**Start with A → B.** A developer with a CPU and no API keys should be able to run a small EGFR example, inspect accepted and rejected inputs, and verify every output file. Build that path before introducing a server, a model training job, or an agent framework.

The [README](../README.md) documents the implemented CLI, CPU workbench and optional extensions. A–H have been exercised locally, including the real CPU docking, MCP and Compose browser smoke tests. The optional worker formats, async queue and modeling modules have conformance tests. External LLM, planner and native GPU runtime integrations require deployment-specific provider credentials, software, checkpoints or stock files for their live checks.

For a single developer, implement C → D → E → F → G → H after the first demo. With multiple contributors, use the dependencies below.

| Delivery | User-visible result | Completion check |
| --- | --- | --- |
| First demo · A + B | Local CLI produces a descriptor-only dossier for supplied molecules | Mixed-input example passes twice offline with identical scientific output |
| CPU workbench · C–H | An offline agent run adds structure QC, calibrated predictions, pose checks and route evidence. A browser displays results and provenance. | Evaluation, MCP, browser and Compose smoke tests pass on frozen inputs |
| Extensions · I | Live providers, generative design, GPU co-folding, research modules and service deployment | Each enabled adapter passes its own conformance and integration tests |

The full design–make–test–analyze (DMTA) workflow starts from a target and optional variants, proposes analogs or new candidates, evaluates evidence, and produces a ranked dossier with a 3D viewer. Use **EGFR (UniProt `P00533`)** as the first benchmark. Keep target identifiers in inputs and fixtures so other targets can reuse the workflow. Label all predictions and simulated steps as computational evidence.

### Implementation dependencies

| ID | Requires | Owns | Can start with |
| --- | --- | --- | --- |
| A | — | Project setup, shared contracts, fixtures, CI | Empty checkout |
| B | A | CLI, molecule validation, dossier, audit writer | Mixed-input fixture |
| C | A | Target structure and variant analysis | Local CIF, PAE and annotation samples |
| D | A | QSAR, descriptors and applicability domain | Frozen activity data |
| E | A | Pose QC and retrosynthesis | Prepared receptor, poses and route examples |
| F | B | MCP tools and bounded supervisor | Injected C–E results for protocol tests |
| G | B | HTML viewer and CPU container | B dossier and a fixture structure |
| H | C, D, E, F, G | Integrated CPU run, benchmarks and release checks | Real local adapters |
| I | Relevant adapter contract | Optional capabilities | Independent of CPU release |

A unlocks B–E. B unlocks F and G. Merge each change when its own checks pass. Reserve the combined check for H. **Keep one Python package and one local process for the CLI.** CLI, MCP and web handlers call the same Python functions. Introduce a network boundary only for a worker or separately deployed service that needs one.

## 2. First implementation PR

### A · Set up only what the demo imports

- Use Python 3.11+ with one root `pyproject.toml` and a committed `uv.lock`. Start with Pydantic v2 and RDKit. Put pytest, pytest-socket, Ruff and mypy in the dev group. Use an installable `src/workbench/` package.
- Add `.gitignore` entries for virtual environments, caches, secrets, downloaded data, weights and `runs/`. Keep small reviewed fixtures and expected outputs versioned. Include setup and demo commands in `README.md`.
- Create `shared/schemas.py` under the package, the sample input below and a minimal example of a successful and rejected result. Validate them in `tests/test_contracts.py`. Agree on the signatures for canonicalization and QED in A so D and E can use fixed input/output pairs while B is in progress. Add stage-specific models alongside their implementations.
- Configure CI to sync from the lock once per job, cache the uv download directory by OS, Python and lock hash, then run lint, type checks and offline tests. Keep the base job focused on A and B. Collect C–H tests only in the CPU job.

`evals/fixtures/demo.json` is the acceptance input for B.

```json
{
  "target": {"uniprot_id": "P00533"},
  "seed": 42,
  "candidates": [
    {"id": "a", "smiles": "CCO"},
    {"id": "b", "smiles": "OCC"},
    {"id": "c", "smiles": "C1CC"},
    {"id": "d", "smiles": "c1ccccc1"}
  ]
}
```

These inputs exercise the software. They carry no EGFR activity labels.

```bash
# Bootstrap once after writing pyproject.toml. Commit uv.lock with it.
uv lock
uv sync --locked
uv run --locked pytest -q --disable-socket tests/test_contracts.py
```

### B · Ship one complete run

1. Write `tests/test_demo.py` against the CLI and expected files first. Implement `workbench.cli` with standard-library argument parsing. Let `pipeline.run(request, providers, output_dir)` own the workflow so other entry points can reuse it.
2. Implement `chemistry/validation.py`. Parse and sanitize with RDKit, reject empty or invalid molecules, and emit canonical isomeric SMILES. Keep the first occurrence of each canonical structure. Preserve all input IDs and link duplicates to the retained ID.
3. Implement `chemistry/descriptors.py` and `dossier.py`. Compute QED once per unique valid molecule. Sort by descending QED, then ascending candidate ID. Mark the ranking `descriptor_only`. Display unavailable evidence as missing. Never infer target potency from this order.
4. Implement `shared/audit.py` and the run directory contract below. Add `tests/test_audit.py` for checksum verification, interrupted writes and output collisions.

```bash
set -eu
uv run --locked ruff check .
uv run --locked mypy src/workbench
uv run --locked pytest -q --disable-socket tests/test_demo.py tests/test_audit.py
out="$(mktemp -d)"
uv run --locked python -m workbench.cli run --offline --input evals/fixtures/demo.json --out "$out/run"
uv run --locked python -m workbench.cli verify "$out/run"
```

**Acceptance** — The ranked IDs are `["d", "a"]` in that order. `b` points to `a`. `c` is rejected with `INVALID_SMILES`. All four appear in the dossier. The demo test uses a temporary directory and repeats the run in a fresh directory and compares dossier bytes, verifies both manifests, then changes one artifact and expects verification to fail. Also test an all-invalid batch, duplicate input IDs and an existing destination. No Docker, network, model downloads or credentials are needed after dependency installation.

## 3. Contracts shared by all work

### Requests and evidence

Use strict Pydantic models with unknown fields forbidden at external boundaries. Keep the shared types small.

| Type | Required behavior |
| --- | --- |
| `RunRequest` | Schema version defaulting to 1, target, integer seed defaulting to 42, nonempty ordered candidate list with unique IDs. Add explicit stage selection as stages ship. |
| `TargetSpec` | UniProt accession for the demo. For sequence providers accept a sequence instead. Identify pocket residues by chain, position and optional insertion code, with an explicit numbering convention. |
| `StageResult[T]` | Stage, subject ID, status, typed payload when available, stable reason codes, warnings, provider and evidence source. Distinguish computed, retrieved, fixture and simulated evidence. |
| `Dossier` | Input-order outcomes, ranked IDs, ranking policy and version, evidence references, limitations and exclusions. Keep volatile run metadata outside this file. |
| `RunManifest` | Schema version, run ID, UTC times, input and config hashes, code revision when available, dependency lock hash, seeds, provider and model versions, data and weight hashes where applicable, artifact inventory. |

- Use `OK`, `REJECTED`, `DUPLICATE`, `SKIPPED` and `ERROR`. A rejection requires nonempty `rejection_reasons`. A duplicate requires `duplicate_of`. Missing optional evidence gets a skip reason. A required provider failure is an error. Never silently substitute simulated evidence.
- Reject malformed requests before work starts. Complete valid batches even when individual candidates fail QC. Return exit code 0 for a completed evaluation, including an empty ranking, 2 for invalid requests and 1 for execution or verification failures.
- Apply gates to the relevant evidence. A rejected pose cannot enter the viewer as an accepted complex. Preserve independent ligand results. Exclude candidates missing required evidence from the corresponding ranking and explain why.

### Run directory and reproducibility

Write `input.json`, `config.json`, `dossier.json`, `trace.jsonl` and optional `artifacts/` in a fresh staging directory. Record per-call stage, subject, provider, status, timing and input/output references in the trace. Omit credentials. Write `manifest.json` last, then publish the directory without overwriting an existing run.

- Hash the exact bytes of every file except the manifest with SHA-256. Use relative paths and reject paths outside the run directory. Verification checks the inventory, missing or unexpected files and digest mismatches. Local checksums support integrity checks. Stronger tamper protection requires an independently trusted manifest or immutable storage.
- Use stable JSON serialization, deterministic ordering and finite values. Keep timestamps, run IDs, absolute paths and elapsed times out of the dossier. Seed NumPy, RDKit ETKDGv3, XGBoost and PyTorch where used. Compare floating-point outputs across environments with documented tolerances.
- Offline mode permits only local inputs and cached artifacts. Disable external clients and telemetry. Tests block outbound sockets. Allow loopback only where a transport smoke test requires it. Keep fixture refresh and model training separate from normal runs.
- Track terms and attribution separately for code, weights, data, model outputs and bundled viewer assets. Default distribution requires reviewed permissions for the intended use. Disable unreviewed assets and keep academic-only integrations opt-in and outside default images.

## 4. CPU workbench

Keep application paths below relative to `src/workbench/`. Tests and `evals/fixtures/` live at the repository root. Add dependencies when their first consumer lands. Use a `cpu` extra for the combined CPU workbench, including all C–H dependencies. Keep GPU frameworks, optional planners and vendor SDKs out of that extra. Serialize edits to the root dependency file and regenerate the lock after merging dependency changes.

### C · Structure retrieval and confidence checks

**Files** — `protein_folding/backends/{base,afdb_api}.py`, `protein_folding/confidence_qc.py`, `tests/test_protein_folding.py`.

- Define `FoldingBackend.fetch_or_fold(request: FoldingRequest) -> FoldingResult`. The request carries a target, optional ligand SMILES and seed. Declare supported inputs per backend. The AlphaFold DB adapter retrieves existing structures by accession. Reject unsupported sequence or ligand requests explicitly.
- Return a CIF artifact reference and hash, mapped per-residue pLDDT, optional PAE artifact, optional pTM/ipTM, provider version and license reference. Preserve any affinity output with its native endpoint and units. Keep missing scores null.
- Start with local metadata, CIF, PAE and AlphaMissense fixtures. Implement metadata resolution against a fake HTTP transport first. When enabling live retrieval in I, query `https://alphafold.ebi.ac.uk/api/prediction/{uniprot_id}`. Resolve `cifUrl`, `paeDocUrl` and `amAnnotationsUrl` from metadata when present. Handle empty or ambiguous matches explicitly. Use timeouts, bounded retries and a cache indexed by accession, model version and artifact digest. Never construct versioned filenames.
- Flag pLDDT below 50 as low confidence. Require a mean of at least 70 across a fully mapped requested pocket. Report missing mappings. Skip pocket evaluation when no pocket was supplied. Validate PAE dimensions and summarize within-pocket error when available. Apply the configurable ipTM minimum of 0.6 only to compatible complex predictions. Treat thresholds as project defaults to evaluate.
- Test cached replay with no HTTP calls, changed metadata URLs, optional annotations missing, invalid residue mapping, malformed matrices and values on both sides of each threshold.

### D · QSAR, applicability and property filters

**Files** — `admet_qsar/{data_prep,model,admet_filters}.py`, `tests/test_admet_qsar.py`.

- Freeze a small EGFR ChEMBL sample with provenance, endpoint, units, assay filters, source IDs and checksum. Normalize exact IC50 measurements to molar units before computing pIC50. Document exclusions, duplicate handling and conflicting labels. Reuse B's canonicalization and descriptor functions.
- Group by Bemis–Murcko scaffold before allocating train, calibration and held-out test sets. Keep identical molecules together, define handling for empty scaffolds, and persist split IDs. Assert zero scaffold overlap. Use a separate validation split or grouped folds within training for tuning. Never fall back to a random molecular split.
- Start with Morgan fingerprints (radius 2, 2048 bits), XGBoost regression and split conformal intervals. Save preprocessing, training fingerprints, model, calibration residual quantile, nominal coverage and split hashes together. Fit once offline and load by digest for repeated inference. Report insufficient calibration data explicitly.
- Flag maximum training-set Tanimoto similarity below 0.35 as `OUT_OF_DOMAIN`. Exclude those predictions from the default potency ranking. Report Lipinski, QED, SA-Score and PAINS separately from measured or modeled ADMET endpoints.
- Test unit conversion, scaffold separation, training-only similarity, interval ordering, insufficient data and reproducible inference. Use tiny data to test mechanics. Reserve performance claims for a separate held-out evaluation.

### E · Pose checks and route evidence

**Files** — `docking_qc/{vina_runner,posebusters_gate}.py`, `retrosynthesis/planner.py`, `tests/test_docking_qc.py`, `tests/test_retrosynthesis.py`.

- Start from frozen receptor, ligand and good/bad pose files. Run PoseBusters checks for internal and protein–ligand clashes, stereochemistry, bond geometry and aromatic planarity. Record failed checks and retain rejected poses for audit.
- Add a CPU Vina adapter with explicit prepared inputs, box definition, seed, timeout and versioned output artifacts. Require a mapped receptor and validated ligand. Recheck generated poses before display. Keep docking scores separate from potency estimates.
- Provide an explicitly labeled BRICS/SA-Score heuristic for the CPU demo. Return actual routes only from a configured planner such as AiZynthFinder. Record planner, stock and policy versions.
- Test missing executables, timeouts, rejected poses and heuristic labeling. Missing tools may skip optional stages. Require a real Vina smoke test in the CPU release job. Fixture replay must be explicitly selected.

### F · Orchestration and MCP

**Files** — `mcp_server/server.py`, `agents/{supervisor,workers,tracing}.py`, `tests/test_mcp_agents.py`.

Start with a deterministic supervisor that validates, deduplicates, evaluates, ranks and stops. Use a finite list of proposals for offline iterations. Set configurable iteration, tool-call and wall-time limits. Stop on exhausted proposals, no new valid structures or a reached limit. Cache target-level work once per run and candidate work by canonical structure, relevant config and provider versions. Record cache hits and the stop reason.

Expose these seven typed tools over MCP. Delegate to the same providers used by the CLI. Resolve target configuration and run IDs within the configured workspace.

| Tool | Delegates to |
| --- | --- |
| `validate_and_canonicalize_smiles(smiles)` | B |
| `analyze_target_structure(uniprot_id, pocket_residues=None)` | C |
| `get_alphamissense_hotspots(uniprot_id, top_k=10)` | C |
| `predict_qsar_and_admet(smiles_list, target_id)` | D |
| `run_cofold_or_dock(uniprot_id, ligand_smiles, backend)` | E or an enabled I backend |
| `plan_retrosynthesis(smiles)` | E |
| `generate_candidate_dossier(run_id)` | B, reading a completed run |

Implement Utility, Design, Synthesis and Analyst roles as typed functions first. Validate every proposal and tool result. Keep policies, thresholds and final ranking in code. Test registration, schema failures, repeated proposals, provider errors, budget exhaustion and attempts to bypass QC. Use local JSONL tracing by default.

### G · Viewer and packaging

**Files** — `ui/app.py`, `ui/static/`, `Dockerfile`, `docker-compose.yml`, `.env.example`, `tests/test_ui.py`.

- Serve completed runs in a single FastAPI app. Start with B's table, rejection reasons, missing evidence and downloadable manifest. Read the dossier without recomputing scores. Restrict file access to verified run artifacts.
- Bundle a reviewed local 3Dmol.js build. Render the CIF colored by pLDDT and overlay only accepted poses in the matching coordinate frame. Add the potency/QED/SA-Score Pareto view once D lands.
- Build a CPU image from the lock with no credentials, GPU runtime or startup downloads. Mount the run directory. Document setup, port, fixture provenance, backend selection and license requirements.
- Test an empty ranking, missing structures, escaped input, artifact access and manifest download. In a browser smoke test with external requests blocked, assert that the structure loads and a rejected pose stays hidden.

## 5. H · Integration and release

### One shared acceptance run

As soon as C–E land, replace F's injected providers one at a time. Check in `evals/fixtures/egfr_run.json` with explicit stage selection and references to reviewed local inputs. Include an invalid candidate, duplicate, out-of-domain prediction, failed pose and at least one eligible candidate. Include a pinned local test model with its provenance and digest for this fixture. Run the CPU workflow through the CLI and deterministic supervisor. Add an offline pipeline test for this comparison in `tests/test_egfr_run.py`. Assert the same gate outcomes and ranked IDs for the same proposals.

For the full ranking, require valid molecules, in-domain predictions and all requested mandatory QC checks. Compute Pareto fronts maximizing predicted pIC50 and QED and minimizing SA-Score. Order by front, then candidate ID. Show intervals, warnings and failed checks. Never substitute the descriptor ranking when the requested ranking lacks evidence.

### Evaluation

- `evals/benchmark_egfr.py` reports dataset and split hashes, sample counts, exclusions, regression error, empirical interval coverage and mean width. On a separate labeled active/decoy task, freeze label rules, ranking direction and tie handling before scoring. Report ROC-AUC and EF at 5% using the top `ceil(0.05 * N)` entries. Flag undefined metrics with reasons.
- `evals/eval_agents.py` reports tool-selection accuracy, valid proposals before filtering, duplicate rate, budget stops and QC violations against fixed expected cases. Fail on any accepted result that bypasses a required gate.
- Keep small fixture checks in PR CI. Run the larger held-out benchmark separately and publish measured results with hardware, elapsed time and dataset versions. Establish a baseline before setting regression budgets.

### Verification commands

Run from the repository root. Package the two evaluation scripts in a root `evals/` directory with `__init__.py`. For development, sync once and run only the relevant test file from sections C–G using `uv run --no-sync pytest -q --disable-socket tests/<file>.py`. Run the combined suite on integration. Keep tests that need a browser, external executables or containers under `tests/integration/`.

```bash
set -eu
uv sync --locked --extra cpu
uv run --no-sync ruff check .
uv run --no-sync mypy src/workbench
uv run --no-sync pytest -q --disable-socket --ignore=tests/integration
uv run --no-sync python -m evals.benchmark_egfr --offline
uv run --no-sync python -m evals.eval_agents --offline
docker compose config --quiet
docker compose build
uv run --no-sync pytest -q tests/integration
```

The integration suite owns Compose startup, readiness timeout and teardown. Provision browser binaries and Vina in the release environment before running it. Exercise a real CPU docking run, verify its manifest, check the MCP transport and open the resulting dossier in the browser. Fail the release job on missing prerequisites. Record cold setup time, warm offline demo time and CI duration to identify the next bottleneck.

## 6. I · Extensions with independent release checks

| Extension | Start when | Verify before enabling |
| --- | --- | --- |
| Live data and LLM providers | Local adapter tests pass | Opt-in network tests, bounded retries, schema validation, redacted LangFuse/OpenTelemetry traces and offline replay |
| Analog and de novo proposals | F enforces budgets and QC | Same proposal contract, duplicate filtering and gate adherence as fixed proposals |
| Async GPU workers for Boltz-2 and OpenFold3 | C contract is stable | Submit, poll, cancel, timeout, artifact validation, measured VRAM/latency and license review per model and weight set |
| `af3_academic` | Explicit academic configuration | Non-commercial warning, reviewed access, JSON builder and output parser tests. Exclude from default CPU and GPU images |
| PyTorch modeling primitives | Independent research task | Test incoming/outgoing `TriangleMultiplicativeUpdate` and `AttentionWithPairBias` shapes, masks and gradients in an isolated environment |
| Separate FastAPI services and optional Compose GPU profile | Deployment or resource isolation requires it | Same contract tests as in-process adapters, health checks, job recovery and documented scaling limits |

Maintain the README as features land. Include an architecture diagram, actual benchmark results, license inventory, known limitations and deployment notes. Keep unimplemented providers out of the advertised capability list.
