import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import xgboost as xgb
from rdkit import DataStructs, rdBase
from rdkit.Chem.rdchem import Mol
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
from rdkit.DataStructs.cDataStructs import ExplicitBitVect

from workbench.admet_qsar.data_prep import Activity, load_activity, scaffold_split
from workbench.chemistry.validation import parse_smiles
from workbench.shared.audit import digest_file, json_bytes
from workbench.shared.schemas import Contract, Sha256

FP_SIZE = 2048
RADIUS = 2
AD_MIN = 0.35
GENERATOR = GetMorganGenerator(radius=RADIUS, fpSize=FP_SIZE)


class ModelBundle(Contract):
    format_version: int = 1
    target_id: str
    dataset_sha256: Sha256
    split_ids: dict[str, list[str]]
    split_hashes: dict[str, Sha256]
    counts: dict[str, int]
    exclusions: dict[str, int]
    seed: int
    coverage: float
    radius: int
    fp_size: int
    residual_quantile: float
    training_hex: list[str]
    model_hex: str
    xgboost_version: str
    rdkit_version: str


class Prediction(Contract):
    pic50: float
    lower: float
    upper: float
    nominal_coverage: float
    max_training_similarity: float
    in_domain: bool


def vector(fingerprint: ExplicitBitVect) -> npt.NDArray[np.uint8]:
    array = np.zeros(FP_SIZE, dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(fingerprint, array)
    return array


def activity_fingerprints(rows: list[Activity]) -> list[ExplicitBitVect]:
    result = []
    for row in rows:
        parsed = parse_smiles(row.smiles)
        if parsed is None:
            raise ValueError("invalid canonical activity structure")
        result.append(GENERATOR.GetFingerprint(parsed[1]))
    return result


def conformal_radius(residuals: list[float], coverage: float) -> float:
    if not 0 < coverage < 1:
        raise ValueError("coverage must be between zero and one")
    index = math.ceil((len(residuals) + 1) * coverage)
    if index > len(residuals):
        raise ValueError("INSUFFICIENT_CALIBRATION_DATA")
    return sorted(residuals)[index - 1]


def train(path: Path, target_id: str = "P00533", seed: int = 42, coverage: float = 0.9) -> ModelBundle:
    rows, exclusions = load_activity(path)
    splits = scaffold_split(rows, seed)
    fitted_fps = activity_fingerprints(splits["train"])
    model = xgb.train(
        {"objective": "reg:squarederror", "max_depth": 4, "eta": 0.08, "seed": seed,
         "nthread": 1, "tree_method": "hist"},
        xgb.DMatrix(np.stack([vector(fp) for fp in fitted_fps]), label=[row.pic50 for row in splits["train"]]),
        num_boost_round=100,
    )
    fitted = model.inplace_predict(np.stack([vector(fp) for fp in activity_fingerprints(splits["calibration"])]))
    radius = conformal_radius(
        [abs(float(y) - row.pic50) for y, row in zip(fitted, splits["calibration"], strict=True)], coverage,
    )
    ids = {name: sorted(activity_id for row in batch for activity_id in row.ids) for name, batch in splits.items()}
    split_hashes = {name: hashlib.sha256(json.dumps(batch).encode()).hexdigest() for name, batch in ids.items()}
    return ModelBundle(
        target_id=target_id, dataset_sha256=digest_file(path), split_ids=ids, split_hashes=split_hashes,
        counts={name: len(batch) for name, batch in splits.items()}, exclusions=exclusions, seed=seed,
        coverage=coverage, radius=RADIUS, fp_size=FP_SIZE, residual_quantile=radius,
        training_hex=[DataStructs.BitVectToBinaryText(fp).hex() for fp in fitted_fps],
        model_hex=model.save_raw(raw_format="ubj").hex(), xgboost_version=xgb.__version__,
        rdkit_version=rdBase.rdkitVersion,
    )


@dataclass
class QSARModel:
    bundle: ModelBundle
    model: xgb.Booster
    fingerprints: list[ExplicitBitVect]

    @classmethod
    def load(cls, path: Path, expected_sha256: str) -> "QSARModel":
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected_sha256:
            raise ValueError("QSAR model digest mismatch")
        bundle = ModelBundle.model_validate_json(raw)
        if (bundle.format_version, bundle.radius, bundle.fp_size) != (1, RADIUS, FP_SIZE):
            raise ValueError("unsupported model bundle")
        model = xgb.Booster(params={"nthread": 1})
        model.load_model(bytearray.fromhex(bundle.model_hex))
        fingerprints = [
            DataStructs.CreateFromBinaryText(bytes.fromhex(item))  # type: ignore[arg-type]
            for item in bundle.training_hex
        ]
        if not fingerprints or any(fp.GetNumBits() != FP_SIZE for fp in fingerprints):
            raise ValueError("invalid QSAR training fingerprints")
        return cls(bundle, model, fingerprints)

    def predict(self, molecule: Mol) -> Prediction:
        fp = GENERATOR.GetFingerprint(molecule)
        similarity = max(DataStructs.BulkTanimotoSimilarity(fp, self.fingerprints))
        pic50 = float(self.model.inplace_predict(np.asarray([vector(fp)]))[0])
        return Prediction(
            pic50=pic50, lower=pic50 - self.bundle.residual_quantile,
            upper=pic50 + self.bundle.residual_quantile, nominal_coverage=self.bundle.coverage,
            max_training_similarity=similarity, in_domain=similarity >= AD_MIN,
        )


def save_bundle(bundle: ModelBundle, path: Path) -> str:
    path.write_bytes(json_bytes(bundle))
    return digest_file(path)
