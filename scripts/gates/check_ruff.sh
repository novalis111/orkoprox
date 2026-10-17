#!/usr/bin/env bash
# Gate: ruff check ueber app und tests (Spiegel des Lint-Schritts in .github/workflows/ci.yml).
# Exit: 0 gruen, 1 Verstoss, 3 ruff nicht verfuegbar.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/gates/_werkzeug.sh

"$PY" -m ruff --version >/dev/null 2>&1 || nicht_pruefbar "ruff fehlt ($PY -m ruff)"
exec "$PY" -m ruff check app tests
