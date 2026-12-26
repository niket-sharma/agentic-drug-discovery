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
