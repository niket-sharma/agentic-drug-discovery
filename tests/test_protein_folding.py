import json
from pathlib import Path

import pytest

pytest.importorskip("httpx")
pytest.importorskip("Bio")
import httpx

from workbench.protein_folding.backends.afdb_api import (
    ORIGIN,
    AlphaFoldDB,
    FixtureAlphaFold,
)
from workbench.protein_folding.backends.base import FoldingRequest
from workbench.protein_folding.confidence_qc import check_confidence, hotspots, read_pae
from workbench.shared.schemas import Residue

FIXTURE = Path(__file__).resolve().parents[1] / "evals/fixtures/egfr"
REQUEST = FoldingRequest(uniprot_id="P00533")


def test_confidence_and_annotations(tmp_path):
    result = FixtureAlphaFold(FIXTURE).fetch_or_fold(REQUEST)
    pocket = [Residue(chain="A", position=790), Residue(chain="A", position=793)]
    qc = check_confidence(result, pocket)
    assert qc.mean_pocket_plddt >= 70
    assert qc.mean_pocket_pae is not None
    assert qc.low_confidence_residues
    assert check_confidence(result, pocket, pocket_min=100).reasons == ["LOW_POCKET_PLDDT"]
    assert check_confidence(result, [Residue(chain="X", position=790)]).reasons == ["UNMAPPED_POCKET"]
    assert not check_confidence(result, []).pocket_evaluated
    assert check_confidence(result.model_copy(update={"iptm": 0.59}), []).reasons == ["LOW_IPTM"]
    assert check_confidence(result.model_copy(update={"iptm": 0.6}), []).reasons == []
    assert len(hotspots(result.annotations, 5)) == 5
    bad = tmp_path / "pae.json"
    bad.write_text('[{"predicted_aligned_error": [[0, 1]]}]')
    with pytest.raises(ValueError, match="dimensions"):
        read_pae(bad, 2)


def test_live_resolution_cache_and_missing_annotations(tmp_path):
    requests = []

    def reply(request):
        requests.append(str(request.url))
        if request.url.path == "/api/prediction/P00533":
            return httpx.Response(200, content=json.dumps([
                {"uniprotAccession": "P00533", "latestVersion": 222, "cifUrl": ORIGIN + "/opaque.cif"}
            ]))
        assert request.url.path == "/opaque.cif"
        return httpx.Response(200, content=(FIXTURE / "prediction.cif").read_bytes())

    with httpx.Client(transport=httpx.MockTransport(reply)) as client:
        result = AlphaFoldDB(tmp_path, client).fetch_or_fold(REQUEST)
    assert requests == [ORIGIN + "/api/prediction/P00533", ORIGIN + "/opaque.cif"]
    assert result.annotations is None and result.pae is None
    assert AlphaFoldDB(tmp_path).fetch_or_fold(REQUEST) == result
    with pytest.raises(ValueError, match="accession-only"):
        AlphaFoldDB(tmp_path).fetch_or_fold(FoldingRequest(sequence="ALA"))
    result.cif.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        AlphaFoldDB(tmp_path).fetch_or_fold(REQUEST)
