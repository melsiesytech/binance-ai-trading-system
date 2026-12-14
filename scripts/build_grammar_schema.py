"""Write (or with --check, verify) the grammar JSON Schema from the pydantic models."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from trading_system.strategies.blocks import BLOCKS
from trading_system.strategies.grammar.model import GRAMMAR_VERSION, GrammarSpec

OUT = (
    Path(__file__).resolve().parent.parent
    / "src"
    / "trading_system"
    / "strategies"
    / "grammar"
    / "schema.json"
)


def render() -> str:
    schema = GrammarSpec.model_json_schema()
    schema["$id"] = f"https://trading-system.local/schemas/strategy-grammar-{GRAMMAR_VERSION}.json"
    schema["$defs"]["BlockRef"]["properties"]["block"]["enum"] = sorted(BLOCKS)
    return json.dumps(schema, indent=2, sort_keys=True) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare without writing")
    args = parser.parse_args(argv)
    text = render()
    if args.check:
        if OUT.exists() and OUT.read_text(encoding="utf-8") == text:
            return 0
        print(f"{OUT} is out of date; run scripts/build_grammar_schema.py", file=sys.stderr)
        return 1
    OUT.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
