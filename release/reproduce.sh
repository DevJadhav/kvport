#!/usr/bin/env bash
# CPU smoke check: cache injection on a toy model and the repository layout.
# The full GPU pipeline is described in docs/reproducibility.md.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m pytest -m cpu -q --maxfail=1 tests/integration/test_self_cache.py tests/unit/test_repo_layout.py
echo "smoke check passed"
