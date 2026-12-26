from importlib.metadata import version
from pathlib import Path

from pydantic import JsonValue, TypeAdapter

from workbench.chemistry.validation import parse_smiles
from workbench.shared.audit import digest_file
from workbench.shared.schemas import Contract


class RouteResult(Contract):
    provider: str = "aizynthfinder"
    version: str
    configuration_sha256: str
    stocks: list[str]
    policies: list[str]
    routes: list[JsonValue]


def search_routes(
    smiles: str, config: Path, stocks: list[str], policies: list[str]
) -> RouteResult:
    """Run against a locally installed planner and operator-supplied policy and stock files."""
    from aizynthfinder.aizynthfinder import AiZynthFinder  # type: ignore[import-not-found]

    parsed = parse_smiles(smiles)
    if parsed is None or not stocks or not policies:
        raise ValueError(
            "valid SMILES and explicit stock and policy names are required"
        )
    planner = AiZynthFinder(configfile=str(config))
    planner.stock.select(stocks)
    planner.expansion_policy.select(policies)
    planner.target_smiles = parsed[0]
    planner.tree_search()
    planner.build_routes()
    return RouteResult(
        version=version("aizynthfinder"),
        configuration_sha256=digest_file(config),
        stocks=stocks,
        policies=policies,
        routes=TypeAdapter(list[JsonValue]).validate_python(planner.routes.dicts),
    )
