# Agentic drug discovery workbench

The first milestone validates supplied SMILES, deduplicates them by canonical isomeric
SMILES, and ranks unique molecules by RDKit's quantitative estimate of drug-likeness
(QED). The EGFR target identifies the example run. The descriptor ranking makes no
prediction about EGFR activity.

## Run the offline demo

Use Python 3.11 or newer and uv. The initial dependency installation uses the
package registry. Runs and tests use local files after installation.

```bash
uv sync --locked
uv run --no-sync workbench run --offline --input evals/fixtures/demo.json --out runs/demo
uv run --no-sync workbench verify runs/demo
```

The dossier ranks `d` ahead of `a`, links duplicate `b` to `a`, and rejects `c` with
`INVALID_SMILES`. Use an unused output directory for each run.

| Run file | Contents |
| --- | --- |
| `input.json` | Exact submitted JSON bytes from the CLI |
| `config.json` | Effective seed, mode and ranking policy |
| `dossier.json` | Candidate outcomes in input order and the ranked IDs |
| `trace.jsonl` | Validation and descriptor calls with status and timing |
| `manifest.json` | Run provenance and SHA-256 inventory for the other files |

Verification checks file presence, size and digest against the manifest. The
manifest itself needs a trusted copy for independent tamper detection. A batch
with only rejected candidates still completes with an empty ranking. Exit code
2 indicates invalid input and 1 indicates an execution or verification failure.

## Development

```bash
uv run --no-sync ruff check .
uv run --no-sync mypy src/workbench
uv run --no-sync pytest --disable-socket
```

See the [implementation plan](plan/agentic-drug-discovery-spec-and-implementation-plan.md)
for subsequent milestones.
