import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from workbench.agents.supervisor import Limits, supervise
from workbench.shared.schemas import Dossier, RunRequest

FIXTURE = Path(__file__).with_name("fixtures") / "egfr_run.json"


def evaluate(path: Path) -> dict[str, object]:
    request = RunRequest.model_validate_json(path.read_bytes())
    with TemporaryDirectory() as temporary:
        root = Path(temporary)
        run = root / "full"
        supervise(request, path.parent, run, Limits())
        dossier = Dossier.model_validate_json((run / "dossier.json").read_bytes())
        trace = [json.loads(line) for line in (run / "trace.jsonl").read_text().splitlines()]
        bounded = root / "bounded"
        supervise(request, path.parent, bounded, Limits(tool_calls=4))
        limited = Dossier.model_validate_json((bounded / "dossier.json").read_bytes())
    selected = [(row["subject_id"], row["stage"]) for row in trace if row["stage"] not in {"validate_smiles", "qed"}]
    expected = [(request.target.uniprot_id, "structure")] + [
        (subject, stage) for subject in ("erlotinib", "out-of-domain", "bad-pose")
        for stage in ("qsar", "docking", "retrosynthesis")
    ]
    invalid = sum(row.validation.status == "REJECTED" for row in dossier.candidate_outcomes)
    duplicate = sum(row.validation.status == "DUPLICATE" for row in dossier.candidate_outcomes)
    violations = sorted(set(dossier.ranked_ids) - {"erlotinib"})
    if violations or dossier.ranked_ids != ["erlotinib"] or limited.ranked_ids:
        raise ValueError("agent ranking departed from the required QC gates")
    if selected != expected or limited.stop_reason != "TOOL_CALL_LIMIT":
        raise ValueError("agent tool selection or stop condition changed")
    count = len(request.candidates)
    return {"tool_selection_accuracy": 1.0, "proposal_validity": (count - invalid) / count,
            "duplicate_rate": duplicate / count, "stop_reason": dossier.stop_reason,
            "budget_stop": limited.stop_reason, "qc_violations": len(violations)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true")
    parser.parse_args()
    print(json.dumps(evaluate(FIXTURE), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
