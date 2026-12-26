import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError

from workbench.pipeline import RDKIT, run
from workbench.shared.audit import verify_run
from workbench.shared.schemas import RunRequest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="workbench")
    commands = parser.add_subparsers(dest="command", required=True)

    run_parser = commands.add_parser("run", help="evaluate supplied molecules offline")
    run_parser.add_argument("--offline", action="store_true", help="use local providers (default)")
    run_parser.add_argument("--input", type=Path, required=True)
    run_parser.add_argument("--out", type=Path, required=True)

    verify_parser = commands.add_parser("verify", help="check a completed run's inventory")
    verify_parser.add_argument("directory", type=Path)
    args = parser.parse_args(argv)

    try:
        if args.command == "verify":
            verify_run(args.directory)
            print(f"Verified {args.directory}")
            return 0

        raw_input = args.input.read_bytes()
        try:
            request = RunRequest.model_validate_json(raw_input)
        except ValidationError as error:
            print(f"Invalid request: {error}", file=sys.stderr)
            return 2
        run(request, RDKIT, args.out, raw_input=raw_input)
        print(f"Wrote {args.out}")
        return 0
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
