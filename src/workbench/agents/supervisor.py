from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from typing import Annotated

from pydantic import Field

from workbench.agents.tracing import SupervisorTrace, write_summary
from workbench.agents.workers import design, utility
from workbench.cpu import CpuWorkbench, ExecutionBudget
from workbench.pipeline import RDKIT, TraceEvent, run
from workbench.shared.schemas import (
    Contract,
    Dossier,
    LigandCandidate,
    RunManifest,
    RunRequest,
)


class Limits(Contract):
    iterations: Annotated[int, Field(ge=1, le=100)] = 5
    tool_calls: Annotated[int, Field(ge=1, le=10000)] = 100
    wall_seconds: Annotated[float, Field(gt=0, le=3600)] = 120.0
    batch_size: Annotated[int, Field(ge=1, le=1000)] = 16


@dataclass
class SupervisedWorkbench(CpuWorkbench):
    proposed_count: int = 0
    iterations: int = 0
    selection_stop: str = "EXHAUSTED_PROPOSALS"
    reused: int = 0

    def enrich(self, dossier: Dossier, request: RunRequest, staging: Path, trace: list[TraceEvent]) -> None:
        super().enrich(dossier, request, staging, trace)
        dossier.stop_reason = dossier.stop_reason or self.selection_stop
        assert self.budget is not None
        path = write_summary(staging, SupervisorTrace(
            iterations=self.iterations, stop_reason=dossier.stop_reason, candidates_received=self.proposed_count,
            candidates_evaluated=len(request.candidates), cache_hits=self.reused + self.cache_hits,
            tool_calls=int(self.limits["tool_calls"]) - self.budget.remaining,
        ))
        dossier.evidence_refs.append(path)


def supervise(request: RunRequest, root: Path, out: Path, limits: Limits) -> RunManifest:
    if request.cpu is None:
        raise ValueError("supervisor requires an explicit CPU configuration")
    budget = ExecutionBudget(limits.tool_calls, monotonic() + limits.wall_seconds)
    selected: list[LigandCandidate] = []
    seen: set[str] = set()
    reused = 0
    stop = "ITERATION_LIMIT"
    iterations = 0
    for index in range(limits.iterations):
        if len(selected) >= len(request.candidates):
            stop = "EXHAUSTED_PROPOSALS"
            break
        batch = design(request.candidates, index * limits.batch_size, limits.batch_size)
        previous = len(seen)
        iterations += 1
        for candidate in batch:
            # Reserve baseline validation and descriptor calls as well as the design validation.
            if budget.remaining < 3:
                budget.stop_reason = "TOOL_CALL_LIMIT"
                break
            if not budget.take():
                break
            identity = utility(candidate)
            budget.remaining -= 2
            if identity is not None:
                reused += int(identity in seen)
                seen.add(identity)
            selected.append(candidate)
        if budget.stop_reason is not None:
            stop = budget.stop_reason
            break
        if len(selected) == len(request.candidates):
            stop = "EXHAUSTED_PROPOSALS"
            break
        if len(seen) == previous:
            stop = "NO_NEW_VALID_STRUCTURES"
            break
    if not selected:
        raise ValueError(f"supervisor stopped before evaluating a proposal: {stop}")
    extension = SupervisedWorkbench(
        root=root, options=request.cpu, budget=budget, limits=limits.model_dump(),
        proposed_count=len(request.candidates), iterations=iterations, selection_stop=stop, reused=reused,
    )
    return run(request.model_copy(update={"candidates": selected}), RDKIT, out, extension=extension)
