# AUDITED-PARTIAL-2026-11-27 (orkoprox-befund-buendel-1127-2): nur Fixtures und EOL-Tests geprueft.
"""Beweis-Tests fuer scripts/ovh_modell_drift.py (Exit 0 sauber / 1 Drift / 3 nicht pruefbar).

Netzfrei: die OVH-Live-Liste kommt aus ``--live-json``, der orkoprox-Ersatz ist ein
lokaler HTTP-Server. Die Sabotage-Probe (kuenstlicher Abgang) muss Exit 1 liefern —
ohne sie waere ein Skript, das immer 0 sagt, ebenfalls "gruen".
"""

from __future__ import annotations

import importlib.util
import json
import stat
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "ovh_modell_drift.py"
_spec = importlib.util.spec_from_file_location("ovh_modell_drift", SCRIPT)
assert _spec and _spec.loader
drift = importlib.util.module_from_spec(_spec)
sys.modules["ovh_modell_drift"] = drift  # dataclasses schlagen das Modul per Name nach
_spec.loader.exec_module(drift)  # type: ignore[union-attr]


def _static_catalog() -> dict[str, dict[str, float]]:
    from app.providers.ovh_pricing import OVH_MODEL_PRICING_USD

    return {k: dict(v) for k, v in OVH_MODEL_PRICING_USD.items() if k not in drift.NON_OVH_NAMES}


def _live_payload(extra: dict[str, dict[str, Any]] | None = None, drop: set[str] | None = None) -> dict[str, Any]:
    rows = []
    for name, price in _static_catalog().items():
        if name in (drop or set()):
            continue
        rows.append(
            {
                "id": name,
                "owned_by": "x",
                "context_length": 65536,
                "pricing": {"prompt": repr(price["prompt"]), "completion": repr(price["completion"])},
            }
        )
    for name, row in (extra or {}).items():
        rows.append({"id": name, **row})
    return {"object": "list", "data": rows}


def _cheatsheet(names: list[str], removed: list[str] | None = None) -> str:
    body = ["# Cheatsheet", "", "## Vollständige Modellliste (live OVH)", "", "| Modell | Alias |", "|---|---|"]
    body += [f"| **{n}** | (kein Alias) |" for n in names]
    body += [f"| **{n}** | BEI OVH ENTFERNT (2026-07-17) |" for n in (removed or [])]
    body += ["", "## Eskalations-Kaskade", ""]
    return "\n".join(body) + "\n"


@pytest.fixture(autouse=True)
def _kein_bild_ersatz_im_host_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Die Drift-Wache liest die Settings aus dem Prozess-Env; ein Ersatz-Key des Entwickler-Hosts
    wuerde die EOL-Tests von 'Drift' auf 'sauber' kippen."""
    for var in ("MISTRAL_LP_API_KEY", "IMAGE_EU_BASE_URL", "IMAGE_EU_API_KEY", "IMAGE_EU_MODEL"):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture()
def env(tmp_path: Path) -> dict[str, Path]:
    live = tmp_path / "live.json"
    cheat = tmp_path / "cheat.md"
    live.write_text(json.dumps(_live_payload()), encoding="utf-8")
    cheat.write_text(_cheatsheet(sorted(_static_catalog())), encoding="utf-8")
    return {"live": live, "cheat": cheat, "dir": tmp_path}


# Fester Stichtag: ohne ihn kippt jeder "sauber"-Test, sobald das SDXL-EOL-Fenster (60 Tage
# vor 2027-02-10) erreicht ist. Die EOL-Tests unten setzen ihren eigenen Stichtag.
_HEUTE = "2026-11-27"


def _run(env: dict[str, Path], *extra: str) -> int:
    heute = [] if "--heute" in extra else ["--heute", _HEUTE]
    # Preis-Stichtag fest: die Live-Fixture traegt die Katalogpreise VOR jeder angekuendigten Aenderung.
    # Ohne das kippten neun Tests am 10.12.2026 (Guard-Preise), ohne dass sich Code geaendert haette.
    preis = [] if "--preis-stichtag" in extra else ["--preis-stichtag", _HEUTE]
    return drift.main(["--live-json", str(env["live"]), "--cheatsheet", str(env["cheat"]), *heute, *preis, *extra])


# ─── Exit 0 / 1 / 3 ───────────────────────────────────────────────────────


def test_clean_state_is_exit_0(env: dict[str, Path], capsys: pytest.CaptureFixture[str]) -> None:
    assert _run(env, "--ohne-probe") == 0
    out = capsys.readouterr().out
    assert "SAUBER" in out
    assert "TEILPRUEFUNG" in out  # ehrlich: ohne Probeaufrufe ist es eine Teilpruefung


def test_sabotage_artificial_removal_is_exit_1(env: dict[str, Path], capsys: pytest.CaptureFixture[str]) -> None:
    """Kernbeweis: kuenstlicher Abgang von gpt-oss-120b -> Drift, nicht sauber."""
    assert _run(env, "--ohne-probe", "--simuliere-abgang", "gpt-oss-120b") == 1
    out = capsys.readouterr().out
    assert "[abgang] gpt-oss-120b" in out
    assert "[alias_tot] gpt-oss-120b" in out  # Alias reason zeigt auf das tote Modell
    assert "SIMULATION AKTIV" in out


def test_real_removal_in_live_list_is_exit_1(env: dict[str, Path]) -> None:
    env["live"].write_text(json.dumps(_live_payload(drop={"gpt-oss-20b"})), encoding="utf-8")
    assert _run(env, "--ohne-probe") == 1


def test_new_model_at_ovh_is_exit_1(env: dict[str, Path], capsys: pytest.CaptureFixture[str]) -> None:
    env["live"].write_text(
        json.dumps(_live_payload(extra={"Neues-Modell-9B": {"pricing": {"prompt": "0.1", "completion": "0.2"}}})),
        encoding="utf-8",
    )
    assert _run(env, "--ohne-probe") == 1
    out = capsys.readouterr().out
    assert "[neuzugang] Neues-Modell-9B" in out
    assert "[cheatsheet_neuzugang] Neues-Modell-9B" in out


def test_price_change_is_exit_1(env: dict[str, Path], capsys: pytest.CaptureFixture[str]) -> None:
    payload = _live_payload()
    for row in payload["data"]:
        if row["id"] == "gpt-oss-120b":
            row["pricing"]["completion"] = "0.00000099"
    env["live"].write_text(json.dumps(payload), encoding="utf-8")
    assert _run(env, "--ohne-probe") == 1
    assert "[preis] gpt-oss-120b" in capsys.readouterr().out


def test_unreadable_live_list_is_exit_3_never_clean(env: dict[str, Path]) -> None:
    env["live"].unlink()
    assert _run(env, "--ohne-probe") == 3


def test_empty_live_list_is_exit_3(env: dict[str, Path]) -> None:
    env["live"].write_text(json.dumps({"object": "list", "data": []}), encoding="utf-8")
    assert _run(env, "--ohne-probe") == 3


def test_missing_cheatsheet_is_exit_3(env: dict[str, Path]) -> None:
    env["cheat"].unlink()
    assert _run(env, "--ohne-probe") == 3


def test_cheatsheet_without_table_is_exit_3(env: dict[str, Path]) -> None:
    env["cheat"].write_text("# nichts\n", encoding="utf-8")
    assert _run(env, "--ohne-probe") == 3


def test_no_probe_without_explicit_flag_is_exit_3(env: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    """Fehlen URL/Key, darf der Lauf nicht still 'sauber' sagen."""
    monkeypatch.delenv("ORKOPROX_API_KEY", raising=False)
    assert _run(env) == 3


# ─── Cheatsheet: erst normalisieren, dann am Text gegenpruefen ────────────


def test_spelling_variants_are_not_a_removal(env: dict[str, Path]) -> None:
    names = [n for n in sorted(_static_catalog()) if n not in {"Meta-Llama-3_3-70B-Instruct", "Mistral-Small-3.2-24B-Instruct-2506"}]
    names += ["Meta-Llama-3.3-70B-Instruct", "Mistral-Small-3.2-24B"]  # Punkt statt Unterstrich, Kurzform
    env["cheat"].write_text(_cheatsheet(names), encoding="utf-8")
    assert _run(env, "--ohne-probe") == 0


def test_documented_removed_row_is_not_drift(env: dict[str, Path]) -> None:
    env["cheat"].write_text(
        _cheatsheet(sorted(_static_catalog()), removed=["Llama-3.1-8B-Instruct"]), encoding="utf-8"
    )
    assert _run(env, "--ohne-probe") == 0


def test_cheatsheet_row_for_gone_model_is_drift(env: dict[str, Path], capsys: pytest.CaptureFixture[str]) -> None:
    env["cheat"].write_text(_cheatsheet([*sorted(_static_catalog()), "Qwen3-32B"]), encoding="utf-8")
    assert _run(env, "--ohne-probe") == 1
    assert "[cheatsheet_abgang] Qwen3-32B" in capsys.readouterr().out


def test_cheatsheet_claiming_removed_but_live_is_drift(env: dict[str, Path], capsys: pytest.CaptureFixture[str]) -> None:
    names = [n for n in sorted(_static_catalog()) if n != "gpt-oss-20b"]
    env["cheat"].write_text(_cheatsheet(names, removed=["gpt-oss-20b"]), encoding="utf-8")
    assert _run(env, "--ohne-probe") == 1
    assert "[cheatsheet_falsch_entfernt] gpt-oss-20b" in capsys.readouterr().out


def test_canon_treats_variants_as_equal() -> None:
    assert drift.canon("Meta-Llama-3_3-70B-Instruct") == drift.canon("Meta-Llama-3.3-70B-Instruct")
    assert drift.is_prefix_form("Mistral-Small-3.2-24B", "Mistral-Small-3.2-24B-Instruct-2506")
    assert not drift.is_prefix_form("Qwen3-32B", "Qwen3.5-397B-A17B")
    assert not drift.is_prefix_form("gpt-oss-20b", "gpt-oss-120b")


# ─── Fix-Vorschlag ────────────────────────────────────────────────────────


def test_fix_vorschlag_prints_diffs_and_changes_nothing(
    env: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    before = env["cheat"].read_text(encoding="utf-8")
    pricing = (SCRIPT.parent.parent / "app" / "providers" / "ovh_pricing.py").read_text(encoding="utf-8")
    env["cheat"].write_text(_cheatsheet([*sorted(_static_catalog()), "Qwen3-32B"]), encoding="utf-8")
    env["live"].write_text(
        json.dumps(_live_payload(extra={"Neues-Modell-9B": {"pricing": {"prompt": "0.0000001", "completion": "0.0000002"}}})),
        encoding="utf-8",
    )
    cheat_before = env["cheat"].read_text(encoding="utf-8")
    assert _run(env, "--ohne-probe", "--fix-vorschlag") == 1
    out = capsys.readouterr().out
    assert '+    "Neues-Modell-9B": {' in out
    assert "BEI OVH ENTFERNT" in out
    assert env["cheat"].read_text(encoding="utf-8") == cheat_before != before
    assert (SCRIPT.parent.parent / "app" / "providers" / "ovh_pricing.py").read_text(encoding="utf-8") == pricing


def test_fix_vorschlag_corrects_changed_price(env: dict[str, Path], capsys: pytest.CaptureFixture[str]) -> None:
    payload = _live_payload()
    for row in payload["data"]:
        if row["id"] == "gpt-oss-120b":
            row["pricing"]["completion"] = "0.00000099"
    env["live"].write_text(json.dumps(payload), encoding="utf-8")
    assert _run(env, "--ohne-probe", "--fix-vorschlag") == 1
    out = capsys.readouterr().out
    assert '"completion": 0.00000099' in out


def test_fix_vorschlag_removes_gone_catalog_entry(env: dict[str, Path], capsys: pytest.CaptureFixture[str]) -> None:
    assert _run(env, "--ohne-probe", "--simuliere-abgang", "gpt-oss-20b", "--fix-vorschlag") == 1
    out = capsys.readouterr().out
    assert '-    "gpt-oss-20b": {' in out


# ─── Probeaufrufe gegen einen orkoprox-Ersatz ─────────────────────────────


class _Orkoprox:
    """Minimaler orkoprox: antwortet je Alias mit Status/Content nach Tabelle."""

    def __init__(self, table: dict[str, tuple[int, str]], default: tuple[int, str] = (200, "OK")) -> None:
        outer = self
        self.seen: list[dict[str, Any]] = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length))
                outer.seen.append({"body": body, "auth": self.headers.get("Authorization")})
                status, content = table.get(body["model"], default)
                payload = (
                    {"model": body["model"], "choices": [{"message": {"content": content}}]}
                    if status == 200
                    else {"error": {"message": "nope"}}
                )
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *a: Any) -> None:
                return

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture()
def orkoprox() -> Any:
    servers: list[_Orkoprox] = []

    def make(table: dict[str, tuple[int, str]] | None = None, default: tuple[int, str] = (200, "OK")) -> _Orkoprox:
        server = _Orkoprox(table or {}, default)
        servers.append(server)
        return server

    yield make
    for server in servers:
        server.close()


def test_all_alias_probes_ok_is_exit_0_with_count_and_latency(
    env: dict[str, Path], orkoprox: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    server = orkoprox()
    monkeypatch.setenv("ORKOPROX_API_KEY", "client-key")
    assert _run(env, "--orkoprox-url", server.url) == 0
    out = capsys.readouterr().out
    assert "Probeaufrufe:" in out and "Latenz p50" in out
    probed = {s["body"]["model"] for s in server.seen}
    assert {"reason", "reason_mid", "long_context", "low", "chat", "xhigh"} <= probed
    assert not probed & {"embed", "image", "voice", "voice_hq"}  # kein Chat-Endpunkt
    assert "classify" not in probed  # Ziel ollama/..., ohne --alle-aliase uebersprungen
    assert all(s["body"]["max_tokens"] >= 2000 for s in server.seen)  # Reasoning braucht Budget
    assert all(s["auth"] == "Bearer client-key" for s in server.seen)
    assert "client-key" not in out  # Key nie ausgeben


def test_dead_alias_probe_is_exit_1(
    env: dict[str, Path], orkoprox: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    server = orkoprox({"reason_mid": (404, "")})
    monkeypatch.setenv("ORKOPROX_API_KEY", "client-key")
    assert _run(env, "--orkoprox-url", server.url) == 1
    assert "[probe_fehler] reason_mid" in capsys.readouterr().out


def test_empty_content_probe_is_exit_1(env: dict[str, Path], orkoprox: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    server = orkoprox({"long_context": (200, "")})
    monkeypatch.setenv("ORKOPROX_API_KEY", "client-key")
    assert _run(env, "--orkoprox-url", server.url) == 1


def test_rejected_client_key_is_exit_3(env: dict[str, Path], orkoprox: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    server = orkoprox(default=(401, ""))
    monkeypatch.setenv("ORKOPROX_API_KEY", "falsch")
    assert _run(env, "--orkoprox-url", server.url) == 3


def test_unreachable_orkoprox_is_exit_3_not_all_dead(env: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ORKOPROX_API_KEY", "client-key")
    assert _run(env, "--orkoprox-url", "http://127.0.0.1:9", "--probe-timeout", "2") == 3


# ─── Melden + Rotting-Marker ──────────────────────────────────────────────


@pytest.fixture()
def fake_orko(tmp_path: Path) -> Path:
    scripts = tmp_path / "orko_scripts"
    scripts.mkdir()
    log = tmp_path / "calls.log"
    for name in ("orko_melden.sh", "bump_rotting_part.sh"):
        script = scripts / name
        script.write_text(f'#!/usr/bin/env bash\necho "{name} $*" >> "{log}"\n', encoding="utf-8")
        script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return scripts


def _calls(fake_orko: Path) -> list[str]:
    log = fake_orko.parent / "calls.log"
    return log.read_text(encoding="utf-8").splitlines() if log.exists() else []


def test_drift_is_reported_via_orko_melden_and_not_bumped(
    env: dict[str, Path], fake_orko: Path, orkoprox: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = orkoprox()
    monkeypatch.setenv("ORKOPROX_API_KEY", "k")
    env["live"].write_text(json.dumps(_live_payload(drop={"gpt-oss-20b"})), encoding="utf-8")
    rc = _run(env, "--orkoprox-url", server.url, "--melden", "--bump", "--orko-scripts", str(fake_orko))
    assert rc == 1
    calls = _calls(fake_orko)
    assert len(calls) == 1 and calls[0].startswith("orko_melden.sh warn ovh-drift ")
    assert "gpt-oss-20b" in calls[0]


def test_clean_full_run_bumps_rotting_marker(
    env: dict[str, Path], fake_orko: Path, orkoprox: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = orkoprox()
    monkeypatch.setenv("ORKOPROX_API_KEY", "k")
    rc = _run(env, "--orkoprox-url", server.url, "--melden", "--bump", "--orko-scripts", str(fake_orko))
    assert rc == 0
    assert _calls(fake_orko) == ["bump_rotting_part.sh ovh-model-cheatsheet"]


def test_partial_run_without_probes_never_bumps(env: dict[str, Path], fake_orko: Path) -> None:
    assert _run(env, "--ohne-probe", "--bump", "--orko-scripts", str(fake_orko)) == 0
    assert _calls(fake_orko) == []


def test_simulation_never_reports_or_bumps(env: dict[str, Path], fake_orko: Path) -> None:
    rc = _run(env, "--ohne-probe", "--simuliere-abgang", "gpt-oss-20b", "--melden", "--bump", "--orko-scripts", str(fake_orko))
    assert rc == 1
    assert _calls(fake_orko) == []


def test_cannot_check_is_reported_too(env: dict[str, Path], fake_orko: Path) -> None:
    env["live"].unlink()
    assert _run(env, "--ohne-probe", "--melden", "--orko-scripts", str(fake_orko)) == 3
    calls = _calls(fake_orko)
    assert len(calls) == 1 and "konnte nicht pruefen" in calls[0]


# ─── Angekuendigtes EOL ohne Nachfolger (SDXL, 2027-02-10) ────────────────


def test_eol_outside_warning_window_is_clean(env: dict[str, Path]) -> None:
    # 75 Tage vor dem EOL: noch kein Alarm.
    assert _run(env, "--ohne-probe", "--heute", "2026-11-27") == 0


def test_eol_inside_warning_window_is_exit_1(env: dict[str, Path], capsys: pytest.CaptureFixture[str]) -> None:
    """Sabotage-Probe: ohne die EOL-Pruefung bliebe das hier Exit 0."""
    assert _run(env, "--ohne-probe", "--heute", "2026-12-15") == 1
    out = capsys.readouterr().out
    assert "[eol_ohne_nachfolger] stable-diffusion-xl-base-v10" in out
    assert "EOL 2027-02-10 in 57 Tagen" in out


def test_eol_window_starts_exactly_60_days_before(env: dict[str, Path]) -> None:
    assert _run(env, "--ohne-probe", "--heute", "2026-12-11") == 0  # 61 Tage
    assert _run(env, "--ohne-probe", "--heute", "2026-12-12") == 1  # 60 Tage


def test_eol_reached_is_exit_1_and_names_overrun(env: dict[str, Path], capsys: pytest.CaptureFixture[str]) -> None:
    assert _run(env, "--ohne-probe", "--heute", "2027-02-12") == 1
    assert "erreicht/ueberschritten (2 Tage)" in capsys.readouterr().out


def test_eol_with_configured_image_replacement_is_not_drift_but_visible(
    env: dict[str, Path], capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mit Ersatz-Backend (MISTRAL_LP_API_KEY) ist das SDXL-EOL kein Drift mehr — aber sichtbar."""
    monkeypatch.setenv("MISTRAL_LP_API_KEY", "k")
    assert _run(env, "--ohne-probe", "--heute", "2026-12-15") == 0
    out = capsys.readouterr().out
    assert "Ersatz-Backend konfiguriert (mistral_lp)" in out
    assert "eol_ohne_nachfolger" not in out


def test_eol_without_image_replacement_stays_drift(env: dict[str, Path], capsys: pytest.CaptureFixture[str]) -> None:
    """Gegenprobe zur Sabotage-Probe: ohne Ersatz-Key bleibt es Exit 1 und nennt die Stellschrauben."""
    assert _run(env, "--ohne-probe", "--heute", "2026-12-15") == 1
    assert "IMAGE_BACKEND_CHAIN" in capsys.readouterr().out
