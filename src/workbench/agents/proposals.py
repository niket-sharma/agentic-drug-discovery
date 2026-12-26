import itertools
import json
from collections.abc import Iterable
from pathlib import Path

import httpx
from opentelemetry import trace
from pydantic import TypeAdapter
from rdkit import Chem
from rdkit.Chem import BRICS

from workbench.chemistry.validation import parse_smiles
from workbench.shared.audit import json_bytes
from workbench.shared.schemas import LigandCandidate, RunRequest

PROPOSALS = TypeAdapter(list[str])


def checked_proposals(
    smiles: Iterable[str], request: RunRequest, limit: int
) -> list[LigandCandidate]:
    if not 1 <= limit <= 100:
        raise ValueError("proposal count must be between 1 and 100")
    seen = {
        parsed[0]
        for row in request.candidates
        if (parsed := parse_smiles(row.smiles)) is not None
    }
    ids = {row.id for row in request.candidates}
    result = []
    for index, item in enumerate(itertools.islice(smiles, limit * 20), 1):
        parsed = parse_smiles(item)
        if parsed is not None and parsed[0] not in seen:
            seen.add(parsed[0])
            identifier = f"proposal-{index}"
            while identifier in ids:
                identifier += "-new"
            ids.add(identifier)
            result.append(LigandCandidate(id=identifier, smiles=parsed[0]))
            if len(result) == limit:
                break
    return result


def analogs(request: RunRequest, limit: int) -> list[LigandCandidate]:
    fragments: set[str] = set()
    for candidate in request.candidates[:20]:
        parsed = parse_smiles(candidate.smiles)
        if parsed is not None:
            fragments.update(BRICS.BRICSDecompose(parsed[1]))  # type: ignore[no-untyped-call]
    molecules = [
        Chem.MolFromSmiles(fragment)
        for fragment in sorted(fragments)[:64]
        if "*" in fragment
    ]
    build = BRICS.BRICSBuild(molecules, scrambleReagents=False, maxDepth=2)  # type: ignore[no-untyped-call]
    return checked_proposals((Chem.MolToSmiles(mol) for mol in build), request, limit)


def live_proposals(
    request: RunRequest,
    *,
    endpoint: str,
    model: str,
    api_key: str,
    client: httpx.Client,
    limit: int,
) -> list[LigandCandidate]:
    url = httpx.URL(endpoint)
    if url.scheme != "https" or not url.host or url.userinfo or not api_key:
        raise ValueError("live proposals require an HTTPS endpoint and an API key")
    if not 1 <= limit <= 100:
        raise ValueError("proposal count must be between 1 and 100")
    messages = [
        {
            "role": "system",
            "content": "Return only a JSON array of candidate SMILES strings. "
            "Propose medicinal chemistry candidates for the supplied human target. Maximum "
            + str(limit)
            + ".",
        },
        {
            "role": "user",
            "content": json.dumps(
                {
                    "target": request.target.uniprot_id,
                    "seeds": [item.smiles for item in request.candidates[:20]],
                }
            ),
        },
    ]
    tracer = trace.get_tracer("workbench.proposals")
    with tracer.start_as_current_span(
        "proposal.request", record_exception=False, set_status_on_exception=False
    ) as span:
        span.set_attribute("proposal.limit", limit)
        for attempt in range(3):
            try:
                response = client.post(
                    endpoint,
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={"model": model, "messages": messages, "temperature": 0},
                    timeout=15,
                    follow_redirects=False,
                )
            except httpx.TransportError:
                if attempt == 2:
                    raise RuntimeError("proposal provider transport failed") from None
                continue
            span.set_attribute("http.response.status_code", response.status_code)
            if response.status_code in {429, 502, 503, 504} and attempt < 2:
                continue
            if not response.is_success:
                raise RuntimeError(
                    f"proposal provider returned HTTP {response.status_code}"
                )
            try:
                content = response.json()["choices"][0]["message"]["content"]
                candidates = PROPOSALS.validate_json(content, strict=True)
            except (KeyError, IndexError, TypeError, ValueError):
                raise ValueError(
                    "proposal provider returned an invalid JSON array"
                ) from None
            proposals = checked_proposals(candidates, request, limit)
            span.set_attribute("proposal.accepted", len(proposals))
            return proposals
    raise RuntimeError("proposal provider retry loop exhausted")


def write_replay(
    request: RunRequest, proposals: list[LigandCandidate], source: Path, out: Path
) -> None:
    if out.resolve().parent != source.resolve().parent and request.cpu is not None:
        raise ValueError(
            "write CPU replay requests next to the input to preserve relative fixture paths"
        )
    replay = request.model_copy(
        update={"candidates": [*request.candidates, *proposals]}
    )
    with out.open("xb") as stream:
        stream.write(json_bytes(replay))
