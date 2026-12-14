#!/usr/bin/env python3
# AUDITED-PARTIAL-2026-11-27 (orkoprox-befund-buendel-1127-2): Kopf, load_repo, check_catalog/check_alias_targets, run() gelesen; EOL-Pruefung neu; Rest unveraendert (Vorstand 2026-10-16).
"""OVH-Modell-Drift-Wache: vergleicht die OVH-Live-Modellliste mit dem, was wir glauben.

OVH nimmt Modelle ohne Vorwarnung heraus und fuegt neue hinzu (2026-10-16:
Qwen3-32B, Llama-3.1-8B, Mistral-7B und Qwen3-Coder weg, vier nvr-tts-Modelle
neu). Ohne diese Wache merkt man es erst am 404 eines Kunden. Das Skript prueft

1. OVH-Live (``GET {ovh_base_url}/models``, anonym lesbar) gegen den
   statischen Katalog ``OVH_MODEL_PRICING_USD`` (Namen + Preise),
2. alle Alias-/Default-Ziele (``model_alias_map``, Preis-Alias-Map, Fallback-Map,
   ``ovh_*_model``-Settings, Nachfolger aus ``OVH_DEPRECATED_MODELS``),
   angekuendigte EOL-Termine ohne Nachfolger (``OVH_ANNOUNCED_EOL``, Warnfenster),
3. die Cheatsheet-Tabelle (``OVH_MODEL_CHEATSHEET.md``): Namen normalisieren,
   dann am Text gegenpruefen — Schreibvarianten sind KEIN Abgang,
4. je Alias einen Mini-Chat-Probeaufruf gegen den echten orkoprox
   (grosszuegiges ``max_tokens``, Reasoning-Modelle brauchen Budget).

Exit-Codes (G-TOOL-HONESTY — nie still sauber):
  0  sauber (alles geprueft, nichts weicht ab)
  1  Drift (Neuzugang / Abgang / Alias tot / Preis / Cheatsheet)
  3  konnte nicht (vollstaendig) pruefen (OVH/orkoprox/Key/Datei nicht erreichbar,
     oder Probeaufrufe uebersprungen ohne ``--ohne-probe``)

Beispiele:
  ovh_modell_drift.py --orkoprox-url http://127.0.0.1:8081 --melden --bump
  ovh_modell_drift.py --ohne-probe --fix-vorschlag
  ovh_modell_drift.py --ohne-probe --simuliere-abgang gpt-oss-120b   # Sabotage-Probe -> rc 1

Das Skript liest nur. ``--fix-vorschlag`` gibt Diffs aus, aendert aber nichts.
Der OVH-Key wird nicht gebraucht; der orkoprox-Client-Key kommt aus der
Umgebungsvariable (Default ``ORKOPROX_API_KEY``) und wird nie ausgegeben.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import difflib
import json
import math
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

EXIT_OK = 0
EXIT_DRIFT = 1
EXIT_CANNOT_CHECK = 3

DEFAULT_CHEATSHEET = Path("/home/ingo/daten/Projekte/orko/docs/reference/OVH_MODEL_CHEATSHEET.md")
DEFAULT_ORKO_SCRIPTS = Path.home() / "orko" / "scripts"
DEFAULT_REPO = Path(__file__).resolve().parent.parent
ROTTING_ID = "ovh-model-cheatsheet"
MELDE_SLUG = "ovh-drift"

# Dokumentierte Ausnahmen: Namen im Katalog/Cheatsheet, die KEINE OVH-Modelle sind.
# - ppl: OVH-internes Diagnose-Modell (Cheatsheet "Sondereintraege")
# - stabilityai/...: historischer Alias-Name des Image-Modells (Duplikat-Alias)
NON_OVH_NAMES = frozenset({"ppl", "stabilityai/stable-diffusion-xl-base-1.0"})

# Aliase ohne Chat-Endpunkt: kein Chat-Probeaufruf moeglich.
NON_CHAT_ALIASES = frozenset({"embed", "image", "voice", "voice_hq"})

# Ab so vielen Tagen vor einem angekuendigten EOL ohne Nachfolger meldet die Wache Drift.
EOL_WARN_DAYS = 60

PROBE_PROMPT = "Antworte nur mit dem Wort OK."
PROBE_MAX_TOKENS = 2000


class CheckError(Exception):
    """Ein Prueffeld konnte nicht gelesen werden -> Exit 3, nie still sauber."""


@dataclass
class Finding:
    kind: str  # abgang | neuzugang | alias_tot | preis | cheatsheet_abgang | cheatsheet_neuzugang
    #            | cheatsheet_falsch_entfernt | zurueckgekehrt | probe_fehler
    subject: str
    detail: str

    def line(self) -> str:
        return f"[{self.kind}] {self.subject}: {self.detail}"


@dataclass
class Report:
    findings: list[Finding] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)  # Gruende fuer Exit 3
    probes: list[dict[str, Any]] = field(default_factory=list)
    live_count: int = 0
    simulated: bool = False
    probes_done: bool = False

    @property
    def exit_code(self) -> int:
        if self.skipped:
            return EXIT_CANNOT_CHECK
        return EXIT_DRIFT if self.findings else EXIT_OK


# ─── Normalisierung ────────────────────────────────────────────────────────


def canon(name: str) -> str:
    """Schreibvarianten angleichen: Kleinschreibung, nur Buchstaben/Ziffern, ohne 'instruct'.

    ``Meta-Llama-3_3-70B-Instruct`` == ``Meta-Llama-3.3-70B-Instruct``.
    """
    return re.sub(r"[^a-z0-9]", "", name.lower().replace("instruct", ""))


def canon_no_date(name: str) -> str:
    """Wie ``canon``, zusaetzlich ohne Datumsendung wie ``-2506`` (Kurzformen im Text)."""
    return canon(re.sub(r"-\d{4}$", "", name.strip()))


def is_prefix_form(short: str, full: str) -> bool:
    """True, wenn ``short`` eine Kurzform von ``full`` ist (gleich oder Praefix, normalisiert)."""
    s, f = canon(short), canon(full)
    return bool(s) and (f == s or f.startswith(s))


# ─── Quellen ───────────────────────────────────────────────────────────────


def fetch_live(base_url: str, timeout: float) -> dict[str, dict[str, Any]]:
    """``GET {base_url}/models`` -> ``{id: row}``. Fehler/leer -> CheckError."""
    url = f"{base_url.rstrip('/')}/models"
    try:
        req = urllib.request.Request(url, headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
        raise CheckError(f"OVH-Live-Liste nicht lesbar ({url}): {type(exc).__name__}: {exc}") from exc
    return parse_live(payload, source=url)


def parse_live(payload: Any, *, source: str) -> dict[str, dict[str, Any]]:
    rows = payload.get("data") if isinstance(payload, dict) else None
    live = {
        str(r["id"]).strip(): r
        for r in (rows or [])
        if isinstance(r, dict) and str(r.get("id") or "").strip()
    }
    if not live:
        # Leere Liste ist ein Fehler, kein "OVH hat nichts".
        raise CheckError(f"OVH-Live-Liste leer/ungueltig ({source})")
    return live


@dataclass
class Repo:
    path: Path
    pricing: dict[str, dict[str, float]]
    targets: dict[str, str]  # Quelle -> Modellname (nur OVH-Ziele)
    chat_aliases: dict[str, str]  # Alias -> Ziel (alle, fuer Probeaufrufe)
    deprecated: dict[str, str]  # entferntes Modell -> Nachfolger
    base_url: str
    announced_eol: dict[str, tuple[dt.date, str]] = field(default_factory=dict)  # Modell -> (EOL, Notiz)
    image_ersatz: list[str] = field(default_factory=list)  # konfigurierte Bild-Ersatz-Backends (Env dieses Hosts)


def load_repo(repo: Path, heute: dt.date | None = None) -> Repo:
    """Importiert Katalog und Settings aus dem orkoprox-Repo (nur lesend)."""
    if not (repo / "app" / "providers" / "ovh_pricing.py").is_file():
        raise CheckError(f"orkoprox-Repo nicht gefunden: {repo} (--repo setzen)")
    sys.path.insert(0, str(repo))
    try:
        from app.config import Settings  # type: ignore[import-not-found]
        from app.providers.image_backends import configured_replacements  # type: ignore[import-not-found]
        from app.providers.ovh_catalog import (  # type: ignore[import-not-found]
            OVH_ANNOUNCED_EOL,
            OVH_DEPRECATED_MODELS,
        )
        from app.providers.ovh_pricing import (  # type: ignore[import-not-found]
            OVH_PRICING_MODEL_ALIASES,
            effective_pricing_table,
        )
    except Exception as exc:
        raise CheckError(f"Repo-Import fehlgeschlagen ({repo}): {type(exc).__name__}: {exc}") from exc
    finally:
        sys.path.pop(0)

    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    targets: dict[str, str] = {}

    def add(source: str, target: str) -> None:
        t = target.strip()
        if "/" in t:
            prefix, rest = t.split("/", 1)
            if prefix.lower() not in {"ovh", "ovh_ai_endpoints"}:
                return  # anderer Provider (ollama/..., mistral_lp/...) ist nicht OVH
            t = rest
        if t:
            targets[source] = t

    alias_map = dict(settings.model_alias_map)
    for alias, target in alias_map.items():
        add(f"alias {alias}", target)
    for alias, target in settings.fallback_model_alias_map.items():
        add(f"fallback-alias {alias}", target)
    for alias, model in OVH_PRICING_MODEL_ALIASES.items():
        add(f"preis-alias {alias}", model)
    for field_name in (
        "ovh_model",
        "ovh_vision_model",
        "ovh_vision_premium_model",
        "ovh_image_model",
        "ovh_embedding_model",
        "ovh_whisper_model",
    ):
        add(f"setting {field_name}", str(getattr(settings, field_name, "") or ""))
    for model in settings.ovh_embedding_model_list:
        add(f"setting ovh_embedding_models[{model}]", model)
    deprecated = {e.name: e.successor for e in OVH_DEPRECATED_MODELS.values()}
    for old, new in deprecated.items():
        add(f"nachfolger von {old}", new)
    return Repo(
        path=repo,
        pricing=effective_pricing_table(on=heute),  # inkl. angekuendigter Preise ab Stichtag (--preis-stichtag)
        targets=targets,
        chat_aliases=alias_map,
        deprecated=deprecated,
        base_url=str(settings.ovh_base_url),
        announced_eol={e.name: (e.eol, e.note) for e in OVH_ANNOUNCED_EOL.values()},
        image_ersatz=configured_replacements(settings),
    )


# ─── Pruefungen ────────────────────────────────────────────────────────────


def _price(row: dict[str, Any], axis: str) -> float | None:
    pricing = row.get("pricing")
    if not isinstance(pricing, dict):
        return None
    try:
        return float(pricing.get(axis))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def check_catalog(repo: Repo, live: dict[str, dict[str, Any]], rep: Report) -> None:
    static = {m for m in repo.pricing if m not in NON_OVH_NAMES}
    for gone in sorted(static - live.keys()):
        rep.findings.append(
            Finding("abgang", gone, "steht in OVH_MODEL_PRICING_USD, ist bei OVH live nicht mehr vorhanden")
        )
    for new in sorted(live.keys() - static):
        rep.findings.append(Finding("neuzugang", new, "bei OVH live vorhanden, fehlt in OVH_MODEL_PRICING_USD"))
    for name in sorted(static & live.keys()):
        for axis in ("prompt", "completion"):
            have, want = repo.pricing[name].get(axis), _price(live[name], axis)
            if want is None or have is None:
                continue
            if not math.isclose(have, want, rel_tol=1e-6, abs_tol=1e-12):
                rep.findings.append(
                    Finding("preis", name, f"{axis}: Katalog {have:.10f} USD/Token, OVH live {want:.10f}")
                )
    for old in sorted(repo.deprecated):
        if old in live:
            rep.findings.append(
                Finding(
                    "zurueckgekehrt",
                    old,
                    "steht in OVH_DEPRECATED_MODELS, ist bei OVH aber wieder live — Umleitung verdeckt es",
                )
            )


def check_announced_eol(repo: Repo, live: dict[str, dict[str, Any]], today: dt.date, rep: Report) -> None:
    """Angekuendigtes EOL ohne Nachfolger: ab ``EOL_WARN_DAYS`` vorher Drift, damit es kein stiller 502 wird.

    Ein Nachfolger gilt als gefunden, wenn der Live-Katalog ein Modell fuehrt, das
    weder im statischen Preiskatalog steht noch selbst EOL-gelistet ist — das meldet
    ``check_catalog`` ohnehin als Neuzugang; hier steht dann nur der Zusammenhang.
    """
    for name, (eol, note) in sorted(repo.announced_eol.items()):
        days = (eol - today).days
        if days > EOL_WARN_DAYS:
            continue
        gone = name not in live
        if repo.image_ersatz and name == repo.targets.get("setting ovh_image_model"):
            # Bild-EOL mit konfiguriertem Ersatz (IMAGE_BACKEND_CHAIN): kein Drift, aber sichtbar.
            rep.notes.append(
                f"{name}: EOL {eol.isoformat()} in {days} Tagen, Ersatz-Backend konfiguriert "
                f"({', '.join(repo.image_ersatz)}); Env DIESES Hosts, Prod-.env separat gegenpruefen"
            )
            continue
        state = (
            f"EOL {eol.isoformat()} erreicht/ueberschritten ({-days} Tage)" if days <= 0 else f"EOL {eol.isoformat()} in {days} Tagen"
        )
        suffix = " — bei OVH live bereits entfernt" if gone else ""
        rep.findings.append(
            Finding("eol_ohne_nachfolger", name, f"{state}, {note}{suffix}; Nachfolger/Ersatz entscheiden (Bild: IMAGE_BACKEND_CHAIN, MISTRAL_LP_API_KEY oder IMAGE_EU_*) und Alias umstellen")
        )


def check_alias_targets(repo: Repo, live: dict[str, dict[str, Any]], rep: Report) -> None:
    for source, model in sorted(repo.targets.items()):
        if model in NON_OVH_NAMES:
            continue
        if model not in live:
            rep.findings.append(Finding("alias_tot", model, f"Ziel von {source}, bei OVH live nicht vorhanden"))


_ROW_NAME = re.compile(r"^\|\s*(?:\*\*(?P<bold>[^*]+)\*\*|`(?P<code>[^`]+)`)")


def parse_cheatsheet_rows(text: str) -> list[tuple[str, str]]:
    """``[(Modellname, Zeile)]`` aus den Tabellen unter ``## Vollstaendige Modellliste``."""
    rows: list[tuple[str, str]] = []
    in_section = False
    for line in text.splitlines():
        if line.startswith("## "):
            in_section = bool(re.match(r"^##\s+Vollst", line))
            continue
        if not in_section:
            continue
        match = _ROW_NAME.match(line)
        if match:
            rows.append(((match.group("bold") or match.group("code")).strip(), line))
    return rows


def check_cheatsheet(text: str, live: dict[str, dict[str, Any]], rep: Report) -> None:
    rows = parse_cheatsheet_rows(text)
    if not rows:
        raise CheckError("Cheatsheet: keine Modell-Tabelle unter '## Vollstaendige Modellliste' gefunden")
    for name, line in rows:
        if name in NON_OVH_NAMES:
            continue
        still_there = [m for m in live if is_prefix_form(name, m)]
        documented_gone = bool(re.search(r"entfernt", line, re.IGNORECASE))
        if not still_there and not documented_gone:
            rep.findings.append(
                Finding("cheatsheet_abgang", name, "Cheatsheet fuehrt es als vorhanden, bei OVH live fehlt es")
            )
        if still_there and documented_gone:
            rep.findings.append(
                Finding("cheatsheet_falsch_entfernt", name, "Cheatsheet nennt es entfernt, bei OVH ist es live")
            )
    text_canon = canon(text)
    for model in sorted(live):
        if canon(model) not in text_canon and canon_no_date(model) not in text_canon:
            rep.findings.append(Finding("cheatsheet_neuzugang", model, "bei OVH live, im Cheatsheet nicht erwaehnt"))


def probe_aliases(
    repo: Repo,
    url: str,
    api_key: str,
    *,
    all_aliases: bool,
    timeout: float,
    live: dict[str, dict[str, Any]],
    rep: Report,
) -> None:
    """Je Alias ein Mini-Chat gegen den echten orkoprox. Zahl + Latenz in ``rep.probes``."""
    chosen: list[str] = []
    for alias, target in sorted(repo.chat_aliases.items()):
        if alias in NON_CHAT_ALIASES:
            rep.notes.append(f"Probe {alias}: uebersprungen (kein Chat-Endpunkt)")
        elif not all_aliases and not target.lower().startswith("ovh/"):
            rep.notes.append(f"Probe {alias}: uebersprungen (Ziel {target} ist nicht OVH; --alle-aliase)")
        else:
            chosen.append(alias)

    def one(alias: str) -> dict[str, Any]:
        body = json.dumps(
            {
                "model": alias,
                "messages": [{"role": "user", "content": PROBE_PROMPT}],
                "max_tokens": PROBE_MAX_TOKENS,
                "temperature": 0,
            }
        ).encode()
        req = urllib.request.Request(
            f"{url.rstrip('/')}/v1/chat/completions",
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
                "x-api-key": api_key,
            },
        )
        started = time.monotonic()
        result: dict[str, Any] = {"alias": alias, "status": None, "ms": None, "ok": False, "detail": ""}
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                result["status"] = resp.status
                payload = json.loads(resp.read().decode("utf-8"))
                result["deprecated"] = resp.headers.get("X-Orkoprox-Model-Deprecated")
            content = ((payload.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
            result["ok"] = bool(str(content).strip())
            result["detail"] = "" if result["ok"] else "2xx, aber leerer content"
            result["served_model"] = payload.get("model")
        except urllib.error.HTTPError as exc:
            result["status"] = exc.code
            result["detail"] = f"HTTP {exc.code}"
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            result["detail"] = f"{type(exc).__name__}: {exc}"
        result["ms"] = int((time.monotonic() - started) * 1000)
        return result

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(one, chosen))
    rep.probes = results
    rep.probes_done = True

    # Keine einzige HTTP-Antwort / Auth-Fehler: wir koennen nicht pruefen (Exit 3), nicht "alle Aliase tot".
    if results and all(r["status"] is None for r in results):
        rep.skipped.append(f"orkoprox nicht erreichbar ({url}): {results[0]['detail']}")
        return
    if any(r["status"] in (401, 403) for r in results):
        rep.skipped.append("orkoprox lehnt den Client-Key ab (401/403) — Probeaufrufe nicht aussagekraeftig")
        return
    for r in results:
        if not r["ok"]:
            target = repo.chat_aliases[r["alias"]]
            note = "" if r["status"] is None else f" (HTTP {r['status']})"
            rep.findings.append(
                Finding("probe_fehler", r["alias"], f"Probeaufruf auf {target} ohne brauchbare Antwort: {r['detail']}{note}")
            )


# ─── Fix-Vorschlag (nur Diff, schreibt nichts) ─────────────────────────────


def _diff(path: str, old: str, new: str) -> str:
    return "".join(
        difflib.unified_diff(
            old.splitlines(keepends=True),
            new.splitlines(keepends=True),
            fromfile=f"a/{path}",
            tofile=f"b/{path}",
        )
    )


def _num(value: float) -> str:
    """Preis als Python-Literal im Stil der Katalogdatei (``0.00000014``, ``0.0``)."""
    text = f"{value:.10f}".rstrip("0")
    return text + "0" if text.endswith(".") else text


def fix_pricing_diff(repo: Repo, live: dict[str, dict[str, Any]], findings: list[Finding]) -> str:
    path = repo.path / "app" / "providers" / "ovh_pricing.py"
    old = path.read_text(encoding="utf-8")
    new = old
    for f in findings:
        if f.kind == "abgang":
            block = re.compile(rf'    "{re.escape(f.subject)}": \{{\n(?:        .*\n)*?    \}},\n')
            new = block.sub("", new, count=1)
        elif f.kind == "preis":
            row = live[f.subject]
            prompt, completion = _price(row, "prompt"), _price(row, "completion")
            block = re.compile(
                rf'(    "{re.escape(f.subject)}": \{{\n        "prompt": )[0-9.e-]+(, "completion": )[0-9.e-]+'
            )
            if prompt is not None and completion is not None:
                new = block.sub(
                    lambda m, p=prompt, c=completion: f"{m.group(1)}{_num(p)}{m.group(2)}{_num(c)}",
                    new,
                    count=1,
                )
    additions = ""
    for f in findings:
        if f.kind == "neuzugang":
            row = live[f.subject]
            prompt, completion = _price(row, "prompt") or 0.0, _price(row, "completion") or 0.0
            additions += (
                f"    # {dt.date.today().isoformat()} Neuzugang bei OVH (Drift-Wache)\n"
                f'    "{f.subject}": {{\n'
                f'        "prompt": {_num(prompt)}, "completion": {_num(completion)},\n'
                f'        "image": 0.0, "request": 0.0,\n'
                f"    }},\n"
            )
    if additions:
        marker = "OVH_MODEL_PRICING_USD: Final[dict[str, dict[str, float]]] = {\n"
        new = new.replace(marker, marker + additions, 1)
    return _diff("app/providers/ovh_pricing.py", old, new) if new != old else ""


def fix_cheatsheet_diff(cheatsheet: Path, live: dict[str, dict[str, Any]], findings: list[Finding]) -> str:
    old = cheatsheet.read_text(encoding="utf-8")
    today = dt.date.today().isoformat()
    lines = old.splitlines(keepends=True)
    for f in findings:
        if f.kind != "cheatsheet_abgang":
            continue
        for i, line in enumerate(lines):
            m = _ROW_NAME.match(line)
            if m and (m.group("bold") or m.group("code") or "").strip() == f.subject:
                lines[i] = re.sub(
                    r"\s*\|\s*$",
                    f" **BEI OVH ENTFERNT ({today} live verifiziert: model_not_found).** |",
                    line.rstrip("\n"),
                    count=1,
                ) + "\n"
    stubs = []
    for f in findings:
        if f.kind == "cheatsheet_neuzugang":
            row = live[f.subject]
            ctx = row.get("context_length") or 0
            prompt = (_price(row, "prompt") or 0.0) * 1e6
            completion = (_price(row, "completion") or 0.0) * 1e6
            stubs.append(
                f"| **{f.subject}** | (kein Alias — NEU {today}) | {int(ctx) // 1000}k | {prompt:.2f} | "
                f"{completion:.2f} | {row.get('owned_by', '?')} | Neuzugang, NICHT evaluiert — Handvergleich vor Alias-Vergabe. |\n"
            )
    if stubs:
        idx = next((i for i, ln in enumerate(lines) if ln.startswith("### Sondereintr")), None)
        if idx is not None:
            lines[idx:idx] = [*stubs, "\n"]
    new = "".join(lines)
    return _diff("docs/reference/OVH_MODEL_CHEATSHEET.md", old, new) if new != old else ""


# ─── Ausgabe, Melden, Bump ─────────────────────────────────────────────────


def render(rep: Report) -> str:
    out = [f"OVH live: {rep.live_count} Modelle" + ("  (SIMULATION AKTIV)" if rep.simulated else "")]
    for n in rep.notes:
        out.append(f"  · {n}")
    if rep.probes:
        ok = sum(1 for p in rep.probes if p["ok"])
        lat = sorted(p["ms"] for p in rep.probes if p["ms"] is not None)
        p50 = lat[len(lat) // 2] if lat else 0
        out.append(f"Probeaufrufe: {ok}/{len(rep.probes)} ok, Latenz p50 {p50} ms, max {lat[-1] if lat else 0} ms")
        for p in rep.probes:
            mark = "ok " if p["ok"] else "FEHLER"
            dep = f"  [deprecated: {p['deprecated']}]" if p.get("deprecated") else ""
            out.append(f"  {mark:6} {p['alias']:<14} HTTP {p['status']}  {p['ms']} ms  -> {p.get('served_model') or p['detail']}{dep}")
    for reason in rep.skipped:
        out.append(f"NICHT GEPRUEFT: {reason}")
    for f in rep.findings:
        out.append(f.line())
    verdict = {EXIT_OK: "SAUBER", EXIT_DRIFT: "DRIFT", EXIT_CANNOT_CHECK: "KONNTE NICHT PRUEFEN"}[rep.exit_code]
    out.append(f"=> {verdict} (Exit {rep.exit_code})")
    return "\n".join(out)


def summary(rep: Report) -> str:
    if rep.skipped:
        return "konnte nicht pruefen: " + "; ".join(rep.skipped)
    by_kind: dict[str, list[str]] = {}
    for f in rep.findings:
        by_kind.setdefault(f.kind, []).append(f.subject)
    return "; ".join(f"{k}: {', '.join(v)}" for k, v in sorted(by_kind.items()))[:900]


def melden(scripts_dir: Path, level: str, text: str) -> None:
    script = scripts_dir / "orko_melden.sh"
    if not script.is_file():
        print(f"WARNUNG: {script} fehlt — Meldung nicht abgesetzt", file=sys.stderr)
        return
    subprocess.run([str(script), level, MELDE_SLUG, text], check=False, timeout=60)


def bump(scripts_dir: Path) -> bool:
    script = scripts_dir / "bump_rotting_part.sh"
    if not script.is_file():
        print(f"WARNUNG: {script} fehlt — Marker nicht gebumpt", file=sys.stderr)
        return False
    return subprocess.run([str(script), ROTTING_ID], check=False, timeout=60).returncode == 0


# ─── main ──────────────────────────────────────────────────────────────────


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    p.add_argument("--repo", type=Path, default=DEFAULT_REPO, help="orkoprox-Repo (Default: Elternordner des Skripts)")
    p.add_argument("--cheatsheet", type=Path, default=DEFAULT_CHEATSHEET)
    p.add_argument("--ovh-base-url", help="Default: ovh_base_url aus den Settings")
    p.add_argument("--live-json", type=Path, help="statt Netz: gespeicherte /v1/models-Antwort lesen")
    p.add_argument("--timeout", type=float, default=15.0)
    p.add_argument("--orkoprox-url", default=os.environ.get("ORKOPROX_URL", ""))
    p.add_argument("--key-env", default="ORKOPROX_API_KEY", help="Umgebungsvariable mit dem orkoprox-Client-Key")
    p.add_argument("--alle-aliase", action="store_true", help="auch Aliase mit Nicht-OVH-Ziel proben")
    p.add_argument("--ohne-probe", action="store_true", help="Probeaufrufe bewusst auslassen (Teilpruefung)")
    p.add_argument("--probe-timeout", type=float, default=120.0)
    p.add_argument("--fix-vorschlag", action="store_true", help="Diffs fuer Katalog + Cheatsheet ausgeben")
    p.add_argument("--json", action="store_true", help="Ergebnis als JSON")
    p.add_argument("--melden", action="store_true", help="bei Drift/Nicht-Pruefbar: orko_melden.sh warn ovh-drift")
    p.add_argument("--bump", action="store_true", help=f"bei sauberem Vollauf: bump_rotting_part.sh {ROTTING_ID}")
    p.add_argument("--orko-scripts", type=Path, default=DEFAULT_ORKO_SCRIPTS)
    p.add_argument("--heute", type=dt.date.fromisoformat, default=None, metavar="JJJJ-MM-TT",
                   help="Stichtag fuer die EOL-Pruefung (Default: heute; fuer Tests/Sabotage-Probe)")
    p.add_argument("--preis-stichtag", type=dt.date.fromisoformat, default=None, metavar="JJJJ-MM-TT",
                   help="Stichtag fuer angekuendigte Preise (Default: heute; Tests setzen ihn fest, sonst kippen sie am Stichtag)")
    p.add_argument("--simuliere-abgang", action="append", default=[], metavar="MODELL",
                   help="Sabotage-Probe: Modell aus der Live-Liste entfernen (Exit muss 1 sein)")
    p.add_argument("--simuliere-neuzugang", action="append", default=[], metavar="MODELL",
                   help="Sabotage-Probe: Modell zur Live-Liste hinzufuegen")
    return p


def run(args: argparse.Namespace) -> tuple[Report, dict[str, dict[str, Any]] | None, Repo | None]:
    rep = Report()
    repo = load_repo(args.repo, args.preis_stichtag)
    if args.live_json:
        try:
            live = parse_live(json.loads(args.live_json.read_text(encoding="utf-8")), source=str(args.live_json))
        except (OSError, ValueError) as exc:
            raise CheckError(f"--live-json nicht lesbar: {exc}") from exc
    else:
        live = fetch_live(args.ovh_base_url or repo.base_url, args.timeout)
    for name in args.simuliere_abgang:
        live.pop(name, None)
        rep.simulated = True
    for name in args.simuliere_neuzugang:
        live[name] = {"id": name, "pricing": {"prompt": "0", "completion": "0"}, "owned_by": "simuliert"}
        rep.simulated = True
    rep.live_count = len(live)

    check_catalog(repo, live, rep)
    check_alias_targets(repo, live, rep)
    check_announced_eol(repo, live, args.heute or dt.date.today(), rep)
    try:
        cheat_text = args.cheatsheet.read_text(encoding="utf-8")
    except OSError as exc:
        rep.skipped.append(f"Cheatsheet nicht lesbar ({args.cheatsheet}): {exc}")
    else:
        try:
            check_cheatsheet(cheat_text, live, rep)
        except CheckError as exc:
            rep.skipped.append(str(exc))

    if args.ohne_probe:
        rep.notes.append("Probeaufrufe bewusst ausgelassen (--ohne-probe): TEILPRUEFUNG, kein Marker-Bump")
    else:
        key = os.environ.get(args.key_env, "")
        if not args.orkoprox_url or not key:
            rep.skipped.append(
                f"Probeaufrufe nicht moeglich: --orkoprox-url und ${args.key_env} setzen (oder --ohne-probe)"
            )
        else:
            probe_aliases(
                repo, args.orkoprox_url, key, all_aliases=args.alle_aliase, timeout=args.probe_timeout, live=live, rep=rep
            )
    return rep, live, repo


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        rep, live, repo = run(args)
    except CheckError as exc:
        print(f"NICHT GEPRUEFT: {exc}\n=> KONNTE NICHT PRUEFEN (Exit {EXIT_CANNOT_CHECK})")
        if args.melden:
            melden(args.orko_scripts, "warn", f"Drift-Wache konnte nicht pruefen: {exc}"[:900])
        return EXIT_CANNOT_CHECK

    if args.json:
        print(
            json.dumps(
                {
                    "exit": rep.exit_code,
                    "live_models": rep.live_count,
                    "simulated": rep.simulated,
                    "findings": [vars(f) for f in rep.findings],
                    "skipped": rep.skipped,
                    "probes": rep.probes,
                    "notes": rep.notes,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        print(render(rep))

    if args.fix_vorschlag and live is not None and repo is not None and rep.findings:
        diffs = [fix_pricing_diff(repo, live, rep.findings)]
        if args.cheatsheet.is_file():
            diffs.append(fix_cheatsheet_diff(args.cheatsheet, live, rep.findings))
        text = "\n".join(d for d in diffs if d)
        print("\n--- FIX-VORSCHLAG (nur Diff, nichts geaendert) ---\n" + (text or "(kein mechanischer Vorschlag moeglich)"))

    if not rep.simulated:
        if args.melden and rep.exit_code != EXIT_OK:
            melden(args.orko_scripts, "warn", summary(rep))
        if args.bump and rep.exit_code == EXIT_OK and rep.probes_done:
            print("Marker gebumpt." if bump(args.orko_scripts) else "WARNUNG: Marker-Bump fehlgeschlagen")
    return rep.exit_code


if __name__ == "__main__":
    sys.exit(main())
