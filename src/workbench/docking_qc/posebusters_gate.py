from pathlib import Path

from posebusters import PoseBusters
from rdkit import Chem

from workbench.shared.schemas import Contract


class PoseAssessment(Contract):
    failed_checks: list[str]
    pose_artifact: str | None = None
    receptor_artifact: str | None = None
    score_kcal_mol: float | None = None
    protocol: str


def check_pose(path: Path, receptor: Path, canonical: str) -> list[str]:
    with Chem.SDMolSupplier(str(path)) as supplier:
        if len(supplier) != 1 or supplier[0] is None:
            return ["POSE_READ_FAILED"]
        pose = supplier[0]
    if not pose.GetNumConformers() or not pose.GetConformer().Is3D():
        return ["POSE_NOT_3D"]
    if Chem.MolToSmiles(pose, isomericSmiles=True) != canonical:
        return ["POSE_STEREOCHEMISTRY_OR_IDENTITY_MISMATCH"]
    report = PoseBusters(config="dock", max_workers=0).bust(pose, mol_cond=receptor)
    if len(report.index) != 1:
        return ["POSE_QC_INCOMPLETE"]
    return sorted(str(name) for name, verdict in report.iloc[0].items() if verdict != True)  # noqa: E712
