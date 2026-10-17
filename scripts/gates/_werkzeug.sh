#!/usr/bin/env bash
# Gemeinsamer Helfer der Gate-Skripte (per `source` eingebunden).
# Exit-Konvention aller Gates: 0 gruen, 1 rot (Verstoss), 3 = nicht pruefbar (Werkzeug fehlt).
# rc 3 ist NIE gruen.

if [ -x .venv/bin/python ]; then
  PY=.venv/bin/python
else
  PY=python3
fi

nicht_pruefbar() {
  echo "❓ KONNTE NICHT PRUEFEN: $1" >&2
  exit 3
}
