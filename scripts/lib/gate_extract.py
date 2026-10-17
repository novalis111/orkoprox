# AUDITED-2026-10-17 (orkoprox-befund-buendel-1016-2): Tiefen-Audit, Datei vollstaendig gelesen.
"""Gate-Extraktor fuer den Pre-Push-Hook (`.githooks/pre-push`).

Warum es das gibt: Der Hook ist die einzige Gate-Liste (SSOT). Das orko-Werkzeug
`orko_branch_gates.py` faehrt auf Wellen-Branches genau dieselben Hook-Zeilen - es
fuehrt keine zweite Liste. Dafuer laedt es dieses Modul per Dateipfad (kein Paket,
nur stdlib) und liest die Gate-Kommandos aus dem Hook-Text.

Mengen-Gegenprobe (zwei bewusst verschiedene Wege):

1. Extraktion (`extract_gate_cmds`): erkennt genau die Form
   ``[ENV=wert ...] bash scripts/gates/check_<name>.sh [args]``.
2. Zaehlung (`count_gate_lines`): jede Nicht-Kommentar-Zeile, die irgendwo
   ``scripts/gates/check_`` enthaelt - egal mit welchem Praefix (``sh``, ``./``,
   Subshell, Wrapper ...).

`verify_extraction` verlangt, dass jede gezaehlte Zeile auch extrahiert wurde. Eine
Gate-Zeile in unerkannter Form (Blindfleck) faellt so auf, statt still nie gefahren
zu werden.

CLI (HOOK = letztes Argument, Default `.githooks/pre-push` im Repo-Root):

    gate_extract.py --list [HOOK]         Kommandos, eins pro Zeile, rc 0
    gate_extract.py --verify [HOOK]       rc 0 gedeckt, 1 Blindfleck, 2 ungedeckt/unlesbar
    gate_extract.py --fingerprint [HOOK]  `<anzahl>:<sha256[:32]>`, rc 0; unlesbar rc 2
"""

from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_HOOK = REPO_ROOT / ".githooks" / "pre-push"

_GATE_MARKER = "scripts/gates/check_"
# Argumente ohne `|`, `;`, `&`: ein Suffix wie `|| true` verschluckt den rc des Gates. So eine
# Zeile wird gezaehlt, aber nicht extrahiert -> Blindfleck (rc 1) statt still gruen.
_GATE_RE = re.compile(
    r"(?:[A-Za-z_][A-Za-z0-9_]*=\S*\s+)*bash\s+scripts/gates/check_[a-z0-9_]+\.sh(?:\s+[^|;&]*)?"
)


def _logische_zeilen(text: str) -> list[str]:
    """Gestrippte Zeilen ohne Leer- und Kommentarzeilen."""
    zeilen: list[str] = []
    for roh in text.splitlines():
        zeile = roh.strip()
        if not zeile or zeile.startswith("#"):
            continue
        zeilen.append(zeile)
    return zeilen


def extract_gate_cmds(text: str) -> list[str]:
    """Gate-Kommandos in Hook-Reihenfolge, ohne Duplikate (Weg 1: strenge Form)."""
    gefunden: list[str] = []
    for zeile in _logische_zeilen(text):
        if _GATE_RE.fullmatch(zeile) and zeile not in gefunden:
            gefunden.append(zeile)
    return gefunden


def count_gate_lines(text: str) -> list[str]:
    """Alle Nicht-Kommentar-Zeilen mit `scripts/gates/check_` (Weg 2: lockere Zaehlung)."""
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
    """`<anzahl>:<sha256-hex[:32]>` ueber die sortierte Kommandoliste (reihenfolgeunabhaengig)."""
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
