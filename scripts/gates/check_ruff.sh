#!/usr/bin/env bash
# Gate: ruff check over app and tests (mirrors the lint step in .github/workflows/ci.yml).
# Exit: 0 green, 1 violation, 3 ruff not available.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/gates/_werkzeug.sh

"$PY" -m ruff --version >/dev/null 2>&1 || nicht_pruefbar "ruff fehlt ($PY -m ruff)"
exec "$PY" -m ruff check app tests
