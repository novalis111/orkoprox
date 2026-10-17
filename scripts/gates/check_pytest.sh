#!/usr/bin/env bash
# Gate: pytest -q (Spiegel des Test-Schritts in .github/workflows/ci.yml).
# Exit: 0 gruen, 1 rot (auch rc 5 = nichts gesammelt), 3 pytest nicht verfuegbar.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/gates/_werkzeug.sh

"$PY" -m pytest --version >/dev/null 2>&1 || nicht_pruefbar "pytest fehlt ($PY -m pytest)"
exec "$PY" -m pytest -q
