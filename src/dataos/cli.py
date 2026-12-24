from __future__ import annotations

import argparse
import json
import sys


def main(argv: list[str] | None = None) -> int:
    from dataos.core.env import load_dotenv

    load_dotenv()
    raw_args = list(sys.argv[1:] if argv is None else argv)
    if raw_args and raw_args[0] == "dynamics":
        from dataos_dynamics.cli import main as dynamics_main

        return dynamics_main(raw_args[1:])
    parser = _build_parser()
    args = parser.parse_args(raw_args)
    result = _cmd_run(args)
    print(json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False, default=str))
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dataos",
        description="Run the DataOS agent loop from one JSON config.",
    )
    parser.add_argument("config", help="PTB run config JSON path")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="resume the config's existing workspace (default: fresh instance, "
             "auto-suffixed (1)(2)... when the name is taken)",
    )
    return parser


def _cmd_run(args: argparse.Namespace) -> dict[str, object]:
    from dataos.agent.loop import run_auto
    from dataos.agent.run_config import load_auto_run_config

    return run_auto(load_auto_run_config(args.config, resume=args.resume))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main(sys.argv[1:]))
