import json
import sys
from importlib.metadata import version
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import rdDistGeom

from workbench.chemistry.validation import parse_smiles
from workbench.docking_qc.vina_runner import DockBox, DockedPose
from workbench.shared.audit import json_bytes


def main() -> None:
    from meeko import (
        MoleculePreparation,
        PDBQTMolecule,
        PDBQTWriterLegacy,
        RDKitMolCreate,
    )
    from vina import Vina

    receptor, destination = map(Path, sys.argv[1:])
    request = json.load(sys.stdin)
    box = DockBox.model_validate_json(json.dumps(request["box"]))
    seed = int(request["seed"]) % (2**31 - 2) + 1
    parsed = parse_smiles(request["smiles"])
    if parsed is None:
        raise ValueError("invalid docking ligand")
    molecule = Chem.AddHs(parsed[1])
    params = rdDistGeom.ETKDGv3()
    params.randomSeed = seed  # type: ignore[assignment]
    if rdDistGeom.EmbedMolecule(molecule, params) != 0:
        raise ValueError("ligand embedding failed")
    setups = MoleculePreparation().prepare(molecule)
    ligand, ok, error = PDBQTWriterLegacy.write_string(setups[0])
    if not ok:
        raise ValueError(f"Meeko ligand preparation failed: {error}")
    vina = Vina(sf_name="vina", cpu=1, seed=seed, verbosity=0)
    vina.set_receptor(str(receptor))
    vina.set_ligand_from_string(ligand)
    vina.compute_vina_maps(center=list(box.center), box_size=list(box.size))
    vina.dock(exhaustiveness=box.exhaustiveness, n_poses=5)
    poses = vina.poses(n_poses=1)
    pose = RDKitMolCreate.from_pdbqt_mol(PDBQTMolecule(poses, skip_typing=True))[0]
    if pose is None:
        raise ValueError("Meeko could not convert the Vina pose")
    pose = Chem.RemoveHs(pose)
    result = DockedPose(
        score=float(vina.energies(n_poses=1)[0][0]), version=version("vina"), pdbqt=poses,
        sdf=Chem.MolToMolBlock(pose) + "\n$$$$\n",
    )
    destination.write_bytes(json_bytes(result))


if __name__ == "__main__":
    main()
