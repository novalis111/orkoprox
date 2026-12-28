"""Gate extractor for the pre-push hook (`.githooks/pre-push`).

The hook is the only list of gates. Other tooling can load this module by file
path (stdlib only) and run exactly the hook's gate commands without keeping a
second list.

Cross-check by two deliberately different routes:

1. Extraction (`extract_gate_cmds`): recognises exactly the form
   ``[ENV=value ...] bash scripts/gates/check_<name>.sh [args]``.
2. Counting (`count_gate_lines`): every non-comment line containing
   ``scripts/gates/check_`` anywhere, with any prefix (``sh``, ``./``, subshell,
   wrapper ...).

`verify_extraction` requires every counted line to be extracted, so a gate line
in an unrecognised form shows up instead of silently never running.

CLI (HOOK = last argument, default `.githooks/pre-push` in the repo root):

    gate_extract.py --list [HOOK]         commands, one per line, rc 0
    gate_extract.py --verify [HOOK]       rc 0 covered, 1 blind spot, 2 uncovered/unreadable
    gate_extract.py --fingerprint [HOOK]  `<count>:<sha256[:32]>`, rc 0; unreadable rc 2
"""

from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_HOOK = REPO_ROOT / ".githooks" / "pre-push"

_GATE_MARKER = "scripts/gates/check_"
# Arguments without `|`, `;`, `&`: a suffix like `|| true` swallows the gate's rc.
# Such a line is counted but not extracted -> blind spot (rc 1) instead of silently
# green.
_GATE_RE = re.compile(
    r"(?:[A-Za-z_][A-Za-z0-9_]*=\S*\s+)*bash\s+scripts/gates/check_[a-z0-9_]+\.sh(?:\s+[^|;&]*)?"
)


def _logische_zeilen(text: str) -> list[str]:
    """Stripped lines without empty and comment lines."""
    zeilen: list[str] = []
    for roh in text.splitlines():
        zeile = roh.strip()
        if not zeile or zeile.startswith("#"):
            continue
        zeilen.append(zeile)
    return zeilen


def extract_gate_cmds(text: str) -> list[str]:
    """Gate commands in hook order, without duplicates (route 1: strict form)."""
    gefunden: list[str] = []
    for zeile in _logische_zeilen(text):
        if _GATE_RE.fullmatch(zeile) and zeile not in gefunden:
            gefunden.append(zeile)
    return gefunden


def count_gate_lines(text: str) -> list[str]:
    """All non-comment lines with `scripts/gates/check_` (route 2: loose counting)."""
    return [zeile for zeile in _logische_zeilen(text) if _GATE_MARKER in zeile]


def verify_extraction(hook_text: str) -> tuple[int, list[str], str]:
    """Gegenprobe: (rc, fehlende_zeilen, meldung). 0 gedeckt, 1 Blindfleck, 2 ungedeckt."""
    gezaehlt = count_gate_lines(hook_text)
    if not gezaehlt:
        return 2, [], "UNGEDECKT: keine einzige Gate-Zeile (scripts/gates/check_) im Hook gefunden"
    extrahiert = set(extract_gate_cmds(hook_text))
    fehlend: list[str] = []
    for zeile in gezaehlt:
        if zeile not in extrahiert and zeile not in fehlend:
            fehlend.append(zeile)
    if fehlend:
        return (
            1,
            fehlend,
            (
                f"BLINDFLECK: {len(fehlend)} Gate-Zeile(n) in unerkannter Form "
                "(erwartet: [ENV=x] bash scripts/gates/check_<name>.sh)"
            ),
        )
    return 0, [], f"OK: {len(extrahiert)} Gate-Kommando(s), Zaehlung und Extraktion decken sich"


def gate_fingerprint(text: str) -> str:
    """`<count>:<sha256-hex[:32]>` over the sorted command list (order independent)."""
    cmds = sorted(extract_gate_cmds(text))
    digest = hashlib.sha256("\n".join(cmds).encode("utf-8")).hexdigest()[:32]
    return f"{len(cmds)}:{digest}"


def main(argv: list[str]) -> int:
    modi = {"--list", "--verify", "--fingerprint"}
    if len(argv) < 2 or argv[1] not in modi:
        print("Aufruf: gate_extract.py --list|--verify|--fingerprint [HOOK]", file=sys.stderr)
        return 2
    modus = argv[1]
    hook = Path(argv[-1]) if len(argv) > 2 else DEFAULT_HOOK
    try:
        text = hook.read_text(encoding="utf-8")
    except OSError as exc:
        print(f"Hook unlesbar: {hook} ({exc})", file=sys.stderr)
        return 2

    if modus == "--list":
        for cmd in extract_gate_cmds(text):
            print(cmd)
        return 0
    if modus == "--fingerprint":
        print(gate_fingerprint(text))
        return 0
    rc, fehlend, meldung = verify_extraction(text)
    print(meldung)
    for zeile in fehlend:
        print(f"  fehlt: {zeile}")
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv))
