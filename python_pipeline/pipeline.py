"""Command-line pipeline for the OpenAI Paris travel-guide notebook."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

if __package__ in (None, ""):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from python_pipeline.chat import format_conversation, run_conversation
    from python_pipeline.config import DEFAULT_MODEL, MAX_TOKENS, TEMPERATURE
else:
    from .chat import format_conversation, run_conversation
    from .config import DEFAULT_MODEL, MAX_TOKENS, TEMPERATURE


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the three-question Paris tour-guide conversation from "
            "workspace/workspace/notebook.ipynb."
        )
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="OpenAI chat model.")
    parser.add_argument("--temperature", type=float, default=TEMPERATURE)
    parser.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    parser.add_argument(
        "--question",
        action="append",
        dest="questions",
        help="Override the default questions; repeat the option for multiple turns.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the constructed conversation without calling the API.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        conversation = run_conversation(
            args.questions,
            model=args.model,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            dry_run=args.dry_run,
        )
    except RuntimeError as exc:
        print(f"Error: {exc}")
        return 1

    print(format_conversation(conversation))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
