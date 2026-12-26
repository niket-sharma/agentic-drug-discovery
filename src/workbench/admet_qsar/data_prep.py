import csv
import hashlib
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import median

from rdkit.Chem.Scaffolds import MurckoScaffold

from workbench.chemistry.validation import parse_smiles

MOLAR_FACTORS = {"M": 1.0, "mM": 1e-3, "uM": 1e-6, "nM": 1e-9, "pM": 1e-12}


@dataclass(frozen=True)
class Activity:
    smiles: str
    scaffold: str
    pic50: float
    ids: tuple[str, ...]


def to_pic50(value: float, unit: str) -> float:
    factor = MOLAR_FACTORS.get(unit)
    if factor is None or not math.isfinite(value) or value <= 0 or value * factor <= 0:
        raise ValueError("expected a positive finite IC50 in supported units")
    return -math.log10(value * factor)


def load_activity(path: Path) -> tuple[list[Activity], dict[str, int]]:
    observations: dict[str, list[tuple[float, str]]] = defaultdict(list)
    scaffolds: dict[str, str] = {}
    exclusions: Counter[str] = Counter()
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if (
                row["standard_type"] != "IC50" or row["standard_relation"] != "="
                or row["assay_type"] != "B" or row["data_validity_comment"]
                or row["potential_duplicate"] == "1"
            ):
                exclusions["endpoint_or_quality_filter"] += 1
                continue
            parsed = parse_smiles(row["canonical_smiles"])
            if parsed is None:
                exclusions["invalid_smiles"] += 1
                continue
            try:
                potency = to_pic50(float(row["standard_value"]), row["standard_units"])
            except ValueError:
                exclusions["invalid_measurement"] += 1
                continue
            smiles, mol = parsed
            observations[smiles].append((potency, row["activity_id"]))
            scaffolds[smiles] = str(MurckoScaffold.MurckoScaffoldSmiles(mol=mol)) or "<acyclic>"  # type: ignore[no-untyped-call]
    activities = []
    for smiles, values in sorted(observations.items()):
        labels, ids = zip(*values, strict=True)
        if max(labels) - min(labels) > 2.0:
            exclusions["conflicting_measurements"] += len(values)
            continue
        activities.append(Activity(smiles, scaffolds[smiles], median(labels), tuple(sorted(ids))))
    return activities, dict(exclusions)


def scaffold_split(rows: list[Activity], seed: int) -> dict[str, list[Activity]]:
    groups: dict[str, list[Activity]] = defaultdict(list)
    for row in rows:
        groups[row.scaffold].append(row)
    if len(groups) < 3:
        raise ValueError("need at least three independent scaffold groups")
    order = sorted(groups, key=lambda key: hashlib.sha256(f"{seed}/{key}".encode()).digest())
    held_out = max(1, len(order) // 5)
    keys = {"test": order[:held_out], "calibration": order[held_out:2 * held_out],
            "train": order[2 * held_out:]}
    return {name: [row for key in batch for row in groups[key]] for name, batch in keys.items()}
