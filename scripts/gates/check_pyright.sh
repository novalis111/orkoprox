#!/usr/bin/env bash
# Gate: pyright over app (mirrors the type step in .github/workflows/ci.yml).
# Resolution: $VENV/bin/pyright (including worktree fallback), then uvx pyright; a
# pyright shim on PATH is deliberately not used.
# Exit: 0 green, 1 violation, 3 pyright not available.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/gates/_werkzeug.sh

if [ -n "${VENV:-}" ] && [ -x "$VENV/bin/pyright" ]; then
  exec "$VENV/bin/pyright" app
elif command -v uvx >/dev/null 2>&1; then
  # uvx pyright lives in its own environment: without --pythonpath it does not see the project dependencies.
  exec uvx pyright --pythonpath "$PY" app
fi
nicht_pruefbar "pyright fehlt (.venv/bin/pyright oder uvx)"
