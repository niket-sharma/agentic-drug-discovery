from rdkit.Chem import QED
from rdkit.Chem.rdchem import Mol


def calculate_qed(molecule: Mol) -> float:
    return float(QED.qed(molecule))  # type: ignore[no-untyped-call]
