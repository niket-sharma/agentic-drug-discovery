from collections.abc import Sequence

from workbench.chemistry.validation import parse_smiles
from workbench.shared.schemas import LigandCandidate


def design(proposals: Sequence[LigandCandidate], offset: int, batch_size: int) -> Sequence[LigandCandidate]:
    return proposals[offset:offset + batch_size]


def utility(candidate: LigandCandidate) -> str | None:
    parsed = parse_smiles(candidate.smiles)
    return parsed[0] if parsed is not None else None
