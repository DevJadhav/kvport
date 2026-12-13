"""KVPort CLI."""

from __future__ import annotations

import argparse
import json

from kvport.config import load_data_config, load_model_config
from kvport.data.splits import freeze_splits
from kvport.resources import validate_plan


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="kvport")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check-resources", help="static GPU-cap validation")
    sub.add_parser("freeze-splits", help="write immutable split hashes")
    pins = sub.add_parser("model-pins", help="print pinned model geometry")
    pins.add_argument("name")
    args = p.parse_args(argv)
    if args.cmd == "check-resources":
        units = validate_plan()
        print(json.dumps(units, indent=2, sort_keys=True))
        return 0
    if args.cmd == "freeze-splits":
        cfg = load_data_config("fineweb_edu")
        m = freeze_splits(cfg)
        print(json.dumps(m.hashes, indent=2, sort_keys=True))
        return 0
    if args.cmd == "model-pins":
        cfg = load_model_config(args.name)
        print(cfg.model_dump_json(indent=2))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
