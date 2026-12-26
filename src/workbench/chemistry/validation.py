from rdkit import Chem
from rdkit.Chem.rdchem import Mol


def parse_smiles(smiles: str) -> tuple[str, Mol] | None:
    smiles = smiles.strip()
    if not smiles or "\x00" in smiles or any(character.isspace() for character in smiles):
        return None

    options = Chem.SmilesParserParams()
    options.parseName = False  # type: ignore[assignment]
    options.allowCXSMILES = False  # type: ignore[assignment]
    molecule = Chem.MolFromSmiles(smiles, options)
    if molecule is None or molecule.GetNumAtoms() == 0:
        return None

    canonical = Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)
    return canonical, molecule
