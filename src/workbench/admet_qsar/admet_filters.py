from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams
from rdkit.Chem.rdchem import Mol
from rdkit.Contrib.SA_Score import sascorer

from workbench.chemistry.descriptors import calculate_qed
from workbench.shared.schemas import Contract

params = FilterCatalogParams()
params.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS)
PAINS = FilterCatalog(params)


class Properties(Contract):
    mw: float
    logp: float
    donors: int
    acceptors: int
    lipinski_violations: int
    qed: float
    sa_score: float
    pains_alerts: list[str]


def property_filters(molecule: Mol, qed: float | None = None) -> Properties:
    mw = float(Descriptors.MolWt(molecule))  # type: ignore[attr-defined]
    logp = float(rdMolDescriptors.CalcCrippenDescriptors(molecule)[0])
    donors = int(rdMolDescriptors.CalcNumHBD(molecule))
    acceptors = int(rdMolDescriptors.CalcNumHBA(molecule))
    return Properties(
        mw=mw,
        logp=logp,
        donors=donors,
        acceptors=acceptors,
        lipinski_violations=sum((mw > 500, logp > 5, donors > 5, acceptors > 10)),
        qed=calculate_qed(molecule) if qed is None else qed,
        sa_score=float(sascorer.calculateScore(molecule)),
        pains_alerts=sorted(
            {entry.GetDescription() for entry in PAINS.GetMatches(molecule)}
        ),
    )
