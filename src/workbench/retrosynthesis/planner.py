from rdkit.Chem import BRICS, rdchem
from rdkit.Contrib.SA_Score import sascorer

from workbench.shared.schemas import Contract


class RouteHeuristic(Contract):
    method: str = "BRICS + SA-Score"
    policy_version: str = "1"
    fragments: list[str]
    sa_score: float
    limitation: str = "Fragment and accessibility estimates. No reaction route or stock availability is inferred."


def estimate(molecule: rdchem.Mol, sa_score: float | None = None) -> RouteHeuristic:
    return RouteHeuristic(
        fragments=sorted(BRICS.BRICSDecompose(molecule)),  # type: ignore[no-untyped-call]
        sa_score=float(sascorer.calculateScore(molecule)) if sa_score is None else sa_score,
    )
