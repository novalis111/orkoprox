#!/usr/bin/env bash
# Shared helper of the gate scripts (included via `source`).
# Exit convention of all gates: 0 green, 1 red (violation), 3 = cannot check (tool
# missing). rc 3 is NEVER green.

if [ -x .venv/bin/python ]; then
  VENV=.venv
elif _git_common="$(git rev-parse --path-format=absolute --git-common-dir 2>/dev/null)" && \
     [ -x "$(dirname "$_git_common")/.venv/bin/python" ]; then
  # A git worktree shares .venv with the main checkout (one level above --git-common-dir).
  VENV="$(dirname "$_git_common")/.venv"
else
  VENV=""
fi

if [ -n "$VENV" ]; then
  PY="$VENV/bin/python"
else
  PY=python3
fi

nicht_pruefbar() {
  echo "❓ KONNTE NICHT PRUEFEN: $1" >&2
  exit 3
}
