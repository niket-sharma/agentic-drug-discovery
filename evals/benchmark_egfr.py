import argparse
import json
import math
import platform
from pathlib import Path
from statistics import mean
from time import perf_counter

from workbench.admet_qsar.data_prep import load_activity, scaffold_split
from workbench.admet_qsar.model import QSARModel, save_bundle, train
from workbench.chemistry.validation import parse_smiles
from workbench.shared.audit import digest_file
from workbench.shared.schemas import RunRequest

FIXTURES = Path(__file__).with_name("fixtures")


def enrichment(rows: list[tuple[float, str, bool]]) -> dict[str, object]:
    ranked = sorted(rows, key=lambda row: (-row[0], row[1]))
    positives = sum(row[2] for row in ranked)
    negatives = len(ranked) - positives
    if not positives or not negatives:
        return {"count": len(ranked), "roc_auc": None, "ef_5_percent": None,
                "reason": "both activity classes are required"}
    fraction = math.ceil(0.05 * len(ranked))
    hits = sum(row[2] for row in ranked[:fraction])
    auc = sum(
        1 if pos > neg else 0.5 if pos == neg else 0
        for pos, _, active in ranked if active
        for neg, _, inactive in ranked if not inactive
    ) / (positives * negatives)
    return {"count": len(ranked), "actives": positives, "roc_auc": auc, "top_count": fraction,
            "ef_5_percent": (hits / fraction) / (positives / len(ranked))}


def benchmark(input_path: Path, dataset: Path) -> dict[str, object]:
    start = perf_counter()
    request = RunRequest.model_validate_json(input_path.read_bytes())
    assert request.cpu is not None and request.cpu.model_sha256 is not None
    model = QSARModel.load(input_path.parent / request.cpu.bundle / "qsar.json", request.cpu.model_sha256)
    if digest_file(dataset) != model.bundle.dataset_sha256:
        raise ValueError("activity dataset does not match the model bundle")
    measurements, _ = load_activity(dataset)
    splits = scaffold_split(measurements, model.bundle.seed)
    for name, batch in splits.items():
        if sorted(identifier for row in batch for identifier in row.ids) != model.bundle.split_ids[name]:
            raise ValueError("stored split does not match the activity dataset")
    predictions = []
    labels = []
    for row in splits["test"]:
        parsed = parse_smiles(row.smiles)
        assert parsed is not None
        prediction = model.predict(parsed[1])
        predictions.append((prediction, row.pic50))
        if row.pic50 >= 7 or row.pic50 <= 5:
            labels.append((prediction.pic50, row.smiles, row.pic50 >= 7))
    coverage = mean(pred.lower <= y <= pred.upper for pred, y in predictions)
    return {
        "target": model.bundle.target_id, "dataset_sha256": model.bundle.dataset_sha256,
        "split_hashes": model.bundle.split_hashes, "counts": model.bundle.counts,
        "exclusions": model.bundle.exclusions,
        "mae_pic50": mean(abs(pred.pic50 - y) for pred, y in predictions),
        "nominal_coverage": model.bundle.coverage, "empirical_coverage": coverage,
        "mean_interval_width": mean(pred.upper - pred.lower for pred, _ in predictions),
        "out_of_domain_count": sum(not pred.in_domain for pred, _ in predictions),
        "active_decoy": {"rules": "Measured IC50 <=100 nM active, >=10000 nM inactive. "
                         "Rank by predicted pIC50 descending, then canonical SMILES.",
                         **enrichment(labels)},
        "hardware": platform.machine(), "elapsed_seconds": perf_counter() - start,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--input", type=Path, default=FIXTURES / "egfr_run.json")
    parser.add_argument("--dataset", type=Path, default=FIXTURES / "egfr/activity.csv")
    parser.add_argument("--train-to", type=Path)
    args = parser.parse_args()
    if args.train_to:
        print(save_bundle(train(args.dataset), args.train_to))
    else:
        print(json.dumps(benchmark(args.input, args.dataset), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
