"""Tests of the gate catalog: scripts/lib/gate_extract.py, .githooks/pre-push, scripts/gates/."""

from __future__ import annotations

import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parents[1]
HOOK = REPO / ".githooks" / "pre-push"
EXTRACT = REPO / "scripts" / "lib" / "gate_extract.py"

ERWARTET = [
    "bash scripts/gates/check_ruff.sh",
    "bash scripts/gates/check_pyright.sh",
    "bash scripts/gates/check_pytest.sh",
]


def _lade() -> ModuleType:
    spec = importlib.util.spec_from_file_location("gate_extract_unter_test", EXTRACT)
    assert spec is not None and spec.loader is not None
    modul = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modul)
    return modul


ge = _lade()


@pytest.fixture(scope="module")
def hook_text() -> str:
    return HOOK.read_text(encoding="utf-8")


def _cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(EXTRACT), *args],
        capture_output=True,
        text=True,
        check=False,
        cwd=REPO,
    )


# 1. Echter Hook


def test_echter_hook_liefert_genau_die_drei_gates(hook_text: str) -> None:
    assert ge.extract_gate_cmds(hook_text) == ERWARTET
    rc, fehlend, meldung = ge.verify_extraction(hook_text)
    assert (rc, fehlend) == (0, [])
    assert isinstance(meldung, str)


# 2. Scripts and hook cover each other in both directions


def test_jedes_extrahierte_skript_existiert_und_ist_ausfuehrbar(hook_text: str) -> None:
    for cmd in ge.extract_gate_cmds(hook_text):
        skript = REPO / cmd.split()[-1]
        assert skript.is_file(), skript
        assert os.access(skript, os.X_OK), f"{skript} nicht ausfuehrbar"


def test_kein_verwaistes_gate_skript(hook_text: str) -> None:
    im_hook = {cmd.split()[-1] for cmd in ge.extract_gate_cmds(hook_text)}
    auf_platte = {
        f"scripts/gates/{p.name}" for p in (REPO / "scripts" / "gates").glob("check_*.sh")
    }
    assert auf_platte == im_hook


# 3. Sabotage tests of the cross-check


@pytest.mark.parametrize(
    "zeile",
    [
        "sh scripts/gates/check_x.sh",
        "( bash scripts/gates/check_x.sh )",
        "./scripts/gates/check_x.sh",
        # rc-swallowing suffixes: the gate would run but its failure never count
        "bash scripts/gates/check_x.sh || true",
        "bash scripts/gates/check_x.sh; true",
        "bash scripts/gates/check_x.sh | tail -5",
    ],
)
def test_unerkannte_gate_form_ist_blindfleck(hook_text: str, zeile: str) -> None:
    rc, fehlend, _ = ge.verify_extraction(hook_text + "\n" + zeile + "\n")
    assert rc == 1
    assert zeile in fehlend


@pytest.mark.parametrize("text", ["", "   \n\n", "# nur Kommentar\n# noch einer\n", "echo hallo\n"])
def test_ohne_gate_zeile_ist_ungedeckt(text: str) -> None:
    rc, fehlend, _ = ge.verify_extraction(text)
    assert rc == 2
    assert fehlend == []


# 4. Env prefix and comments


def test_env_praefix_bleibt_im_kommando() -> None:
    zeile = "FOO=1 bash scripts/gates/check_x.sh"
    assert ge.extract_gate_cmds(zeile) == [zeile]
    assert ge.verify_extraction(zeile)[0] == 0


def test_kommentarzeile_zaehlt_nicht() -> None:
    text = "# bash scripts/gates/check_x.sh\n  # sh scripts/gates/check_y.sh\n"
    assert ge.extract_gate_cmds(text) == []
    assert ge.count_gate_lines(text) == []


# 5. One line, at most one command; duplicates


def test_einzelzeile_liefert_hoechstens_ein_kommando() -> None:
    assert ge.extract_gate_cmds("  bash scripts/gates/check_x.sh  ") == [
        "bash scripts/gates/check_x.sh"
    ]
    assert ge.extract_gate_cmds("echo nichts") == []


def test_doppelte_zeilen_erscheinen_einmal() -> None:
    x = "bash scripts/gates/check_x.sh"
    y = "bash scripts/gates/check_y.sh"
    text = f"{x}\n{y}\n{x}\n"
    assert ge.extract_gate_cmds(text) == [
        "bash scripts/gates/check_x.sh",
        "bash scripts/gates/check_y.sh",
    ]


# 6. Fingerprint


def test_fingerprint_format_und_anzahl(hook_text: str) -> None:
    fp = ge.gate_fingerprint(hook_text)
    assert re.fullmatch(r"\d+:[0-9a-f]{32}", fp)
    assert fp.startswith("3:")


def test_fingerprint_reihenfolgeunabhaengig_und_sensibel() -> None:
    a = "bash scripts/gates/check_a.sh\nbash scripts/gates/check_b.sh\n"
    b = "bash scripts/gates/check_b.sh\nbash scripts/gates/check_a.sh\n"
    c = a + "bash scripts/gates/check_c.sh\n"
    assert ge.gate_fingerprint(a) == ge.gate_fingerprint(b)
    assert ge.gate_fingerprint(a) != ge.gate_fingerprint(c)


# 7. CLI


def test_cli_list() -> None:
    res = _cli("--list")
    assert res.returncode == 0
    assert res.stdout.splitlines() == ERWARTET


def test_cli_verify() -> None:
    res = _cli("--verify")
    assert res.returncode == 0
    assert res.stdout.strip()


def test_cli_fingerprint_gleich_funktion(hook_text: str) -> None:
    res = _cli("--fingerprint")
    assert res.returncode == 0
    assert res.stdout.strip() == ge.gate_fingerprint(hook_text)


def test_cli_fingerprint_unlesbarer_hook() -> None:
    assert _cli("--fingerprint", "/nicht/da").returncode == 2


# 8. Hook-Hygiene


def test_hook_verschluckt_keinen_rc(hook_text: str) -> None:
    for zeile in ge.count_gate_lines(hook_text):
        assert "||" not in zeile
        assert not re.search(r";\s*true\b", zeile)


def test_hook_hat_strikten_modus(hook_text: str) -> None:
    code = [z.strip() for z in hook_text.splitlines() if z.strip() and not z.startswith("#")]
    assert code[0] == "set -euo pipefail"
    assert os.access(HOOK, os.X_OK)


# 9. Worktree resolution in scripts/gates/_werkzeug.sh


def test_werkzeug_findet_venv_aus_worktree() -> None:
    """In a worktree without its own .venv, _werkzeug.sh resolves the shared .venv."""
    res = subprocess.run(
        ["bash", "-c", 'source scripts/gates/_werkzeug.sh && printf "%s\\n%s\\n" "$VENV" "$PY"'],
        capture_output=True,
        text=True,
        check=True,
        cwd=REPO,
    )
    venv_line, py_line = res.stdout.splitlines()[:2]
    assert py_line, "PY darf nicht leer sein"
    if not (REPO / ".venv" / "bin" / "python").is_file():
        common = subprocess.run(
            ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
            capture_output=True,
            text=True,
            check=True,
            cwd=REPO,
        ).stdout.strip()
        shared_venv = Path(common).parent / ".venv"
        if (shared_venv / "bin" / "python").is_file():
            assert Path(venv_line) == shared_venv
            assert Path(py_line) == shared_venv / "bin" / "python"
