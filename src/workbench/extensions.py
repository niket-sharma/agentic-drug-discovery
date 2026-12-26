import argparse
import os
from pathlib import Path

import httpx

from workbench.agents.proposals import analogs, live_proposals, write_replay
from workbench.protein_folding.backends.afdb_api import AlphaFoldDB
from workbench.protein_folding.backends.base import FoldingRequest
from workbench.retrosynthesis.aizynth import search_routes
from workbench.shared.schemas import RunRequest


def main() -> None:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    structure = commands.add_parser("fetch-structure")
    structure.add_argument("accession")
    structure.add_argument("--cache", type=Path, required=True)
    structure.add_argument("--live", action="store_true")
    propose = commands.add_parser("propose")
    propose.add_argument("--input", type=Path, required=True)
    propose.add_argument("--out", type=Path, required=True)
    propose.add_argument("--limit", type=int, default=10)
    propose.add_argument("--endpoint")
    propose.add_argument("--model")
    propose.add_argument("--trace-otlp", action="store_true")
    route = commands.add_parser("route")
    route.add_argument("smiles")
    route.add_argument("--config", type=Path, required=True)
    route.add_argument("--stock", action="append", required=True)
    route.add_argument("--policy", action="append", required=True)
    args = parser.parse_args()
    if args.command == "fetch-structure":
        with httpx.Client() as client:
            result = AlphaFoldDB(
                args.cache, client if args.live else None
            ).fetch_or_fold(
                FoldingRequest(uniprot_id=args.accession),
            )
        print(result.model_dump_json())
    elif args.command == "route":
        print(
            search_routes(
                args.smiles, args.config, args.stock, args.policy
            ).model_dump_json()
        )
    else:
        request = RunRequest.model_validate_json(args.input.read_bytes())
        if args.endpoint:
            if not args.model:
                parser.error("--endpoint requires --model")
            if args.trace_otlp:
                if not (
                    os.environ.get("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")
                    or os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT")
                ):
                    parser.error(
                        "--trace-otlp requires an OTLP endpoint in the environment"
                    )
                from workbench.agents.telemetry import configure_live_telemetry

                configure_live_telemetry()
            with httpx.Client() as client:
                items = live_proposals(
                    request,
                    endpoint=args.endpoint,
                    model=args.model,
                    client=client,
                    api_key=os.environ.get("WORKBENCH_LLM_KEY", ""),
                    limit=args.limit,
                )
        else:
            items = analogs(request, args.limit)
        write_replay(request, items, args.input, args.out)
        print(f"Wrote {args.out} with {len(items)} new proposals")


if __name__ == "__main__":
    main()
