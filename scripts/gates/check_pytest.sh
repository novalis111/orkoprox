#!/usr/bin/env bash
# Gate: pytest -q (mirrors the test step in .github/workflows/ci.yml).
# Exit: 0 green, 1 red (including rc 5 = nothing collected), 3 pytest not available.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/gates/_werkzeug.sh

"$PY" -m pytest --version >/dev/null 2>&1 || nicht_pruefbar "pytest fehlt ($PY -m pytest)"
exec "$PY" -m pytest -q
