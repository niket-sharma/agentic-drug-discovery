import json
from pathlib import Path

import pytest

pytest.importorskip("mcp")

import httpx

from workbench.agents.proposals import checked_proposals, live_proposals, write_replay
from workbench.shared.schemas import RunRequest

FIXTURE = Path(__file__).resolve().parents[1] / "evals/fixtures/demo.json"


def test_proposal_validation_and_replay(tmp_path):
    request = RunRequest.model_validate_json(FIXTURE.read_bytes())
    proposals = checked_proposals(["OCC", "C1CC", "CCN", "NCC", "CCC"], request, 2)
    assert [candidate.smiles for candidate in proposals] == ["CCN", "CCC"]
    out = tmp_path / "replay.json"
    write_replay(request, proposals, FIXTURE, out)
    replay = RunRequest.model_validate_json(out.read_bytes())
    assert replay.candidates == request.candidates + proposals
    with pytest.raises(FileExistsError):
        write_replay(request, proposals, FIXTURE, out)


def test_live_proposal_transport_retry_and_response_validation():
    request = RunRequest.model_validate_json(FIXTURE.read_bytes())
    count = 0

    def respond(call):
        nonlocal count
        assert call.headers["Authorization"] == "Bearer scoped-test-key"
        count += 1
        if count == 1:
            return httpx.Response(503)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": json.dumps(["CCN", "NCC"])}}]},
        )

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        result = live_proposals(
            request,
            endpoint="https://example.invalid/v1/chat/completions",
            model="test",
            api_key="scoped-test-key",
            client=client,
            limit=2,
        )
    assert count == 2
    assert [row.smiles for row in result] == ["CCN"]
