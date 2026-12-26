from pathlib import Path

from workbench.shared.audit import json_bytes
from workbench.shared.schemas import Contract


class SupervisorTrace(Contract):
    iterations: int
    stop_reason: str
    candidates_received: int
    candidates_evaluated: int
    cache_hits: int
    tool_calls: int


def write_summary(directory: Path, event: SupervisorTrace) -> str:
    artifact = "artifacts/supervisor.json"
    (directory / artifact).write_bytes(json_bytes(event))
    return artifact
