import asyncio
from pathlib import Path

import pytest

pytest.importorskip("mcp")

from workbench.agents.supervisor import Limits, supervise
from workbench.mcp_server.server import create_server
from workbench.shared.schemas import Dossier, RunRequest

FIXTURE = Path(__file__).resolve().parents[1] / "evals/fixtures/egfr_run.json"


def test_tool_registration_and_schema(tmp_path):
    server = create_server(RunRequest.model_validate_json(FIXTURE.read_bytes()), FIXTURE.parent, tmp_path)

    async def verify():
        tools = await server.list_tools()
        assert {tool.name for tool in tools} == {
            "validate_and_canonicalize_smiles", "analyze_target_structure", "get_alphamissense_hotspots",
            "predict_qsar_and_admet", "run_cofold_or_dock", "plan_retrosynthesis", "generate_candidate_dossier",
        }
        result = await server.call_tool("validate_and_canonicalize_smiles", {"smiles": "C1CC"})
        assert result[1]["status"] == "REJECTED"
        with pytest.raises(Exception, match="run directory name"):
            await server.call_tool("generate_candidate_dossier", {"run_id": "../escape"})

    asyncio.run(verify())


def test_supervisor_budget_blocks_ranking(tmp_path):
    request = RunRequest.model_validate_json(FIXTURE.read_bytes())
    out = tmp_path / "bounded"
    supervise(request, FIXTURE.parent, out, Limits(tool_calls=4))
    dossier = Dossier.model_validate_json((out / "dossier.json").read_bytes())
    assert dossier.stop_reason == "TOOL_CALL_LIMIT"
    assert dossier.ranked_ids == []
    assert len(dossier.candidate_outcomes) == 1
