from workbench.shared.schemas import CandidateOutcome, Dossier, RunConfig, TargetSpec


def build_dossier(
    target: TargetSpec, config: RunConfig, outcomes: list[CandidateOutcome]
) -> Dossier:
    scores = [
        (outcome.descriptors.payload.qed, outcome.id)
        for outcome in outcomes
        if outcome.descriptors.status == "OK" and outcome.descriptors.payload is not None
    ]
    scores.sort(key=lambda score: (-score[0], score[1]))
    return Dossier(
        target=target,
        candidate_outcomes=outcomes,
        ranked_ids=[candidate_id for _, candidate_id in scores],
        ranking_policy=config.ranking_policy,
        ranking_version=config.ranking_version,
        evidence_refs=["input.json", "config.json", "trace.jsonl"],
        missing_evidence=["target_structure", "potency", "admet", "docking", "retrosynthesis"],
        limitations=["QED measures drug-likeness. This ranking provides no target activity evidence."],
    )


def pareto_rank(scores: dict[str, tuple[float, float, float]]) -> list[list[str]]:
    """Return Pareto fronts over three objectives that are all maximized."""
    remaining = set(scores)
    fronts = []
    while remaining:
        front = [
            key for key in sorted(remaining)
            if not any(
                scores[other] != scores[key]
                and all(a >= b for a, b in zip(scores[other], scores[key], strict=True))
                for other in remaining
            )
        ]
        fronts.append(front)
        remaining.difference_update(front)
    return fronts
