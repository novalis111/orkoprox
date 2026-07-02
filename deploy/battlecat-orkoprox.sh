#!/usr/bin/env bash
# battlecat orkoprox launcher (persona-forge local-first instance, Port 8091).
#
# Additive to the productive oekotopia instance — this one adds the Ollama
# (kringer) local-first tier. Runtime secrets live sops-encrypted in the orko
# secrets store; sops decrypts them into the process environment only, never to
# disk. Started as a systemd --user service (Linger=yes → survives reboot).
#
# W1, persona-forge Block A (2026-07-02).
set -euo pipefail

# sops (and age) live in ~/.local/bin, which is not on the systemd --user PATH.
export PATH="/home/ingo/.local/bin:${PATH}"

REPO="/home/ingo/daten/Projekte/40-tools/orkoprox"
SECRET="/home/ingo/daten/Projekte/orko/secrets/battlecat__orkoprox.env"
VENV="${REPO}/.venv"

cd "${REPO}"

# age key for sops (Orko work key). SOPS_AGE_KEY_FILE makes decrypt headless.
export SOPS_AGE_KEY_FILE="${SOPS_AGE_KEY_FILE:-/home/ingo/.config/sops/age/keys.txt}"

# sops exec-env injects the decrypted KEY=VALUE pairs into the child env, then
# execs uvicorn. Secrets never touch the filesystem.
exec sops exec-env "${SECRET}" \
  "exec ${VENV}/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 8091"
