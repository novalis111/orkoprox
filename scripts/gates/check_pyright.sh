#!/usr/bin/env bash
# Gate: pyright ueber app (Spiegel des Typ-Schritts in .github/workflows/ci.yml).
# Aufloesung: .venv/bin/pyright, dann uvx pyright; das pyright-Shim im PATH wird bewusst nicht genutzt.
# Exit: 0 gruen, 1 Verstoss, 3 pyright nicht verfuegbar.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/gates/_werkzeug.sh

if [ -x .venv/bin/pyright ]; then
  exec .venv/bin/pyright app
elif command -v uvx >/dev/null 2>&1; then
  # uvx-pyright lebt in eigener Umgebung: ohne --pythonpath sieht es die Projekt-Abhaengigkeiten nicht.
  exec uvx pyright --pythonpath "$PY" app
fi
nicht_pruefbar "pyright fehlt (.venv/bin/pyright oder uvx)"
