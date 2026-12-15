"""CLI for ml-model-card-gen."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .core import build_model_card, render_json, render_markdown


def build_parser():
    p = argparse.ArgumentParser(
        prog="ml-model-card-gen", description="Generate a model card from a spec JSON."
    )
    p.add_argument("--input", type=Path, required=True, help="spec JSON file")
    p.add_argument(
        "--dataset", type=Path, default=None, help="optional JSONL dataset for training-data stats"
    )
    p.add_argument("--format", choices=["markdown", "json"], default="markdown")
    p.add_argument("--output", "-o", type=Path, default=None)
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        spec = json.loads(args.input.read_text(encoding="utf-8"))
        rows = None
        if args.dataset:
            rows = [
                json.loads(line)
                for line in args.dataset.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        card = build_model_card(spec, dataset_rows=rows)
        text = render_json(card) if args.format == "json" else render_markdown(card)
        if args.output:
            args.output.write_text(text, encoding="utf-8")
            print(f"wrote model card to {args.output}")
        else:
            sys.stdout.write(text)
        return 0
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
