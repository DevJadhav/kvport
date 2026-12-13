#!/usr/bin/env python3
"""Render a handoff-eval parts JSON as readable markdown (prefix tail + outputs per doc).

python scripts/render_samples.py parts.json [out.md] [--h 64] [--n 10]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIELDS = (
    ("native", "NATIVE (receiver prefill, greedy)"),
    ("kvport", "KVPORT (transplanted cache, greedy)"),
    ("cold", "COLD (no prefix, greedy)"),
    ("ref", "REAL TEXT (document continuation)"),
)


def _quote(text: str) -> str:
    return "> " + text.replace("\n", "\n> ") + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("parts")
    ap.add_argument("out", nargs="?", default=None)
    ap.add_argument("--h", default="64", help="horizon (tokens) of the texts to show")
    ap.add_argument("--n", type=int, default=10, help="documents per direction")
    args = ap.parse_args()

    src = Path(args.parts)
    default = src.with_name(src.stem.replace("_parts", "_outputs") + ".md")
    dst = Path(args.out) if args.out else default
    out = [f"# Continuation outputs ({src.name}, first {args.h} tokens)\n"]
    for part in json.loads(src.read_text()):
        for direction, blob in part["directions"].items():
            out.append(f"\n## {direction}\n")
            rows = [r for r in blob["rows"] if "text" in r and args.h in r["text"]["native"]]
            for r in rows[: args.n]:
                div = r["free"]["first_div"]
                out.append(
                    f"\n### doc {r['doc']} — tokens matching native before the first divergence: "
                    f"kvport {div['kvport']}, cold {div['cold']}\n"
                )
                out.append("**PREFIX (last ~80 tokens):**\n\n" + _quote(r["text_prefix_tail"]))
                for key, label in FIELDS:
                    if args.h in r["text"][key]:
                        out.append(f"**{label}:**\n\n" + _quote(r["text"][key][args.h]))
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("\n".join(out))
    print(f"wrote {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
