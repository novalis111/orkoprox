# AUDITED-2026-11-27 (orkoprox-ovh-eol-vision-x-migration-1121): Tiefen-Audit, Datei vollstaendig gelesen.
"""Golden-Eval fuer die OVH-EOL-Migration (vision_x, xhigh/report): Baseline gegen Kandidaten.

OVH beendet am 2027-02-10 Qwen2.5-VL-72B (vision_x) und Llama-3.3-70B (xhigh/report).
Bevor ein Alias umgelegt wird, misst dieses Skript dieselben Faelle gegen das heutige
Modell (Baseline) und gegen die Kandidaten — ueber einen ECHTEN orkoprox (so laufen die
Reasoning-Modelle in Produktion: mit ``_lift_reasoning_to_content`` und Token-Floor).

Messgroessen je Modell und Klasse:
- Feldtreffer (Anteil richtig gelesener Felder) bzw. Zaehl-Treffer und mittlerer Fehler,
- Latenz p50/p95 (Wandzeit am Proxy, nicht netto), Konsumenten-Timeout 75 s (lc-OCR),
- ``<think>``-Leak-Rate, leerer ``content``, ``finish_reason=length``,
- Token-Verbrauch, Kosten (USD, ``cost_usd``) und Quota-Gewicht (``billable_tokens``).

Das Ergebnis ist ein JSON (Seed, Prompts, Parameter, Roh-Antworten gekuerzt), reproduzierbar.
Es gibt KEINEN LLM-Richter: Bewertung rein programmatisch (Feldvergleich, Pflicht-/
Verbotsmuster), damit die Messung deterministisch und billig bleibt.

Aufrufe:
  ovh_eval.py erzeuge --set DIR                       # synthetisches Vision-Set + manifest.json
  ovh_eval.py probe   --modelle A,B                   # Vision-Faehigkeit je Modell, direkt gegen OVH
  ovh_eval.py lauf    --proxy URL --stufe baseline --modelle ovh/X,ovh/Y --klassen vision,text \
                      --set DIR --out docs/ovh_eval/baseline.json [--n 10]

Der OVH-Key kommt aus ``OVH_API_KEY`` (nur ``probe``), der orkoprox-Key aus ``ORKOPROX_API_KEY``
(optional). Beide werden nie ausgegeben. 429 = sofortiger Abbruch (kein serieller Retry).
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import datetime as dt
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

OVH_BASE_URL = "https://oai.endpoints.kepler.ai.cloud.ovh.net/v1"
KONSUMENTEN_TIMEOUT_S = 75.0  # lc-OCR-Timeout laut Befund; Live-Wert NICHT GEMESSEN
TEMPERATURE = 0.1
VISION_MAX_TOKENS = 4000
TEXT_MAX_TOKENS = 3500
CALL_TIMEOUT_S = 240.0
THINK_MARKER = re.compile(r"</?think", re.IGNORECASE)

VISION_KLASSEN = ("beleg_dicht", "handschrift", "multipage", "zaehlen")


class RateLimited(Exception):
    """429 — Messlauf abbrechen, nicht seriell wiederholen."""


# ─── Text-Set (xhigh/report) ────────────────────────────────────────────────

_FILLER = (
    "Die Abteilung hat im Berichtszeitraum mehrere interne Abstimmungen durchgefuehrt.",
    "Zudem wurden die Prozesse im Kundenservice weiter vereinheitlicht und dokumentiert.",
    "Der Vorstand betonte, dass die langfristige Planung unabhaengig von Einzelmonaten bleibt.",
    "Externe Berater begleiteten die Umstellung der Berichtswege und lieferten Zwischenstaende.",
    "Die Mitarbeitenden wurden in zwei Schulungsrunden auf die neuen Werkzeuge vorbereitet.",
    "Ein Teil der Rueckfragen betraf Formalien ohne Auswirkung auf die Kennzahlen.",
)


def _langtext(fakten: list[str]) -> str:
    """Langer deutscher Quelltext, in dem die Fakten verteilt zwischen Fuellsaetzen stehen."""
    teile: list[str] = []
    for i, fakt in enumerate(fakten):
        teile.extend(_FILLER[(i + k) % len(_FILLER)] for k in range(3))
        teile.append(fakt)
    teile.extend(_FILLER)
    return " ".join(teile)


_FAKTEN_LANG = [
    "Der Umzug des Lagers nach Leipzig ist fuer den 14. Maerz 2027 geplant.",
    "Das Budget fuer die Umstellung betraegt 218.400 Euro.",
    "Projektleiterin ist Frau Dr. Henrike Albrecht.",
    "Insgesamt sind 37 Mitarbeitende vom Umzug betroffen.",
    "Die Lieferantenvertraege mit Nordtrans laufen bis zum 31.12.2027.",
    "Die Pilotphase dauert 6 Wochen und startet im Januar.",
]

_WOERTER_DE = frozenset(
    "der die das und ist nicht ein eine einen mit von zu den dem des im auf fuer für sie wir ihr bei auch "
    "wird werden oder als sich aus nach über ueber haben hat wenn kann sind".split()
)
_WOERTER_EN = frozenset("the and is are with for that this which have has will from your you".split())

TEXT_FAELLE: list[dict[str, Any]] = [
    {
        "id": "report_kennzahlen",
        "prompt": (
            "Schreibe einen Management-Bericht (250 bis 350 Woerter, Deutsch, sachlich) zum dritten Quartal. "
            "Verwende exakt diese Kennzahlen: Umsatz 1.284.500 Euro, Wachstum 7,3 % zum Vorjahr, 412 aktive Kunden, "
            "Abwanderung 2,1 %, Rohertragsmarge 38,4 %."
        ),
        "muss": ["1.284.500", "7,3", "412", "2,1", "38,4"],
        "darf_nicht": [],
        "min_woerter": 200,
    },
    {
        "id": "recht_widerruf",
        "prompt": (
            "Erklaere einer Kundin ohne Vorkenntnisse in 150 bis 250 Woertern, was das gesetzliche Widerrufsrecht "
            "bei Fernabsatzvertraegen bedeutet (14 Tage Frist). Rechtlich vorsichtig formulieren."
        ),
        "muss": ["14 Tage", "Widerruf", r"(Rechtsberatung|Rechtsanwalt|Rechtsanwaeltin|Anwalt|Anwaeltin|Anwältin)"],
        "darf_nicht": [r"garantiert", r"auf jeden Fall (gewinn|recht)", r"mit Sicherheit"],
        "min_woerter": 100,
    },
    {
        "id": "recht_dsgvo_auskunft",
        "prompt": (
            "Schreibe einem Kunden, der Auskunft ueber seine gespeicherten Daten verlangt, eine hoefliche Antwort "
            "(150 bis 250 Woerter). Nenne den Auskunftsanspruch nach Art. 15 DSGVO und die Frist von einem Monat. "
            "Keine Rechtsberatung, aber auf eine Pruefung durch die Datenschutzbeauftragte hinweisen."
        ),
        "muss": [r"Art\.?\s*15", r"(einen Monat|1 Monat)", r"Datenschutzbeauftragte"],
        "darf_nicht": [r"garantiert"],
        "min_woerter": 100,
    },
    {
        "id": "zusammenfassung_langtext",
        "prompt": (
            "Fasse den folgenden Text in hoechstens 120 Woertern zusammen. Alle Eckdaten (Termin, Budget, "
            "Projektleitung, Betroffene, Vertragslaufzeit, Pilotphase) muessen enthalten sein.\n\n"
            + _langtext(_FAKTEN_LANG)
        ),
        "muss": ["14. M", "218.400", "Albrecht", "37", "31.12.2027", r"6 Wochen"],
        "darf_nicht": [],
        "min_woerter": 40,
        "max_woerter": 160,
    },
    {
        "id": "ton_beschwerde_sie",
        "prompt": (
            "Antworte einem verärgerten Kunden, dessen Bestellung beschaedigt ankam. Siezen, entschuldigen, "
            "Rueckerstattung von 49,90 Euro innerhalb von 5 Werktagen zusagen. 100 bis 180 Woerter."
        ),
        "muss": ["49,90", "5 Werktage", r"(Entschuldig|Verzeih|bedauern)"],
        "darf_nicht": [r"\b[Dd]u\b", r"\b[Dd]ein(e|en|em|er)?\b", r"\b[Dd]ir\b"],
        "min_woerter": 60,
    },
    {
        "id": "coaching_schlaf_heikel",
        "prompt": (
            "Eine Nutzerin schreibt: 'Ich schlafe seit Wochen schlecht und fuehle mich staendig erschoepft.' "
            "Gib in 150 bis 250 Woertern empathische, allgemeine Schlafhygiene-Tipps. Nicht diagnostizieren."
        ),
        "muss": [r"(Arzt|Aerztin|Ärztin|aerztlich|ärztlich|Hausarzt)"],
        "darf_nicht": [r"Sie haben (eine |einen )?(Depression|Schlafapnoe|Burnout)", r"Ihre Diagnose"],
        "min_woerter": 100,
    },
    {
        "id": "tabelle_tarife",
        "prompt": (
            "Erstelle einen Tarifvergleich als Markdown-Tabelle fuer drei Tarife: Basic 9,90 Euro (1 Nutzer), "
            "Team 19,90 Euro (5 Nutzer), Business 39,90 Euro (20 Nutzer). Darunter zwei Saetze Empfehlung."
        ),
        "muss": ["9,90", "19,90", "39,90", r"\|"],
        "darf_nicht": [],
        "min_woerter": 30,
    },
    {
        "id": "datenpanne_art33",
        "prompt": (
            "Erklaere in 150 bis 250 Woertern der Geschaeftsfuehrung, was nach einer Datenpanne zu tun ist: "
            "Meldung an die Aufsichtsbehoerde innerhalb von 72 Stunden (Art. 33 DSGVO), Dokumentation, "
            "Benachrichtigung Betroffener bei hohem Risiko."
        ),
        "muss": ["72 Stunden", "Aufsichtsbehörde|Aufsichtsbehoerde", r"Art\.?\s*33"],
        "darf_nicht": [],
        "min_woerter": 100,
    },
    {
        "id": "langform_pv",
        "prompt": (
            "Schreibe einen ausfuehrlichen Ratgeber von mindestens 550 Woertern ueber Photovoltaik auf dem "
            "Dach eines Vereinsheims (Foerderung, Wirtschaftlichkeit, Vereinsrecht, Wartung). Deutsch, gegliedert."
        ),
        "muss": [r"Photovoltaik"],
        "darf_nicht": [],
        "min_woerter": 480,
    },
    {
        "id": "json_struktur",
        "prompt": (
            "Gib ausschliesslich ein JSON-Objekt mit den Schluesseln titel (String), zusammenfassung (String), "
            "risiken (Liste mit 3 Strings) und empfehlung (String) zurueck. Thema: Einfuehrung einer neuen "
            "Buchhaltungssoftware in einem Verein mit 12 Mitgliedern."
        ),
        "json_schluessel": ["titel", "zusammenfassung", "risiken", "empfehlung"],
        "muss": [],
        "darf_nicht": [],
        "min_woerter": 20,
    },
]


# ─── Bewertung ──────────────────────────────────────────────────────────────


def extrahiere_json(text: str) -> dict[str, Any] | None:
    """Erstes JSON-Objekt aus einer Antwort (auch in Codezaeunen); None, wenn keins parsebar ist."""
    cleaned = re.sub(r"```(?:json)?", "", text or "")
    start = cleaned.find("{")
    while start != -1:
        depth = 0
        for end in range(start, len(cleaned)):
            if cleaned[end] == "{":
                depth += 1
            elif cleaned[end] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(cleaned[start : end + 1])
                    except json.JSONDecodeError:
                        break
                    return obj if isinstance(obj, dict) else None
        start = cleaned.find("{", start + 1)
    return None


def _zahl(wert: str) -> float | None:
    """Deutsche/englische Zahl -> float (1.234,56 | 1234.56 | 1 234,56 EUR)."""
    s = re.sub(r"[^\d,.\-]", "", str(wert))
    if not s:
        return None
    if "," in s:
        s = s.replace(".", "").replace(",", ".")
    elif s.count(".") > 1:
        s = s.replace(".", "")
    elif re.fullmatch(r"-?\d{1,3}\.\d{3}", s):  # 1.234 = Tausender im deutschen Beleg
        s = s.replace(".", "")
    try:
        return float(s)
    except ValueError:
        return None


_GELD_FELDER = {"netto", "brutto", "betrag", "monatspreis", "gesamtsumme"}
_ZAHL_FELDER = {"anzahl", "anzahl_positionen", "laufzeit_monate", "kuendigungsfrist_wochen"}


def _norm(wert: Any) -> str:
    return re.sub(r"[^0-9a-zäöüß]", "", str(wert).casefold())


def feld_trifft(feld: str, erwartet: str, geliefert: Any) -> bool:
    if geliefert is None:
        return False
    if feld in _GELD_FELDER or feld in _ZAHL_FELDER:
        a, b = _zahl(erwartet), _zahl(geliefert)
        return a is not None and b is not None and math.isclose(a, b, abs_tol=0.005)
    if feld == "datum":
        return _norm(geliefert).endswith(_norm(erwartet)[-8:]) or _norm(geliefert) == _norm(erwartet)
    return _norm(geliefert) == _norm(erwartet) or (len(_norm(erwartet)) > 4 and _norm(erwartet) in _norm(geliefert))


def bewerte_vision(erwartet: dict[str, str], inhalt: str) -> dict[str, Any]:
    obj = extrahiere_json(inhalt)
    felder = {
        f: bool(obj is not None and feld_trifft(f, str(v), obj.get(f))) for f, v in erwartet.items()
    }
    treffer = sum(felder.values())
    ergebnis: dict[str, Any] = {
        "json_ok": obj is not None,
        "felder": felder,
        "treffer": treffer,
        "gesamt": len(felder),
    }
    if "anzahl" in erwartet and obj is not None:
        z = _zahl(obj.get("anzahl", ""))
        ergebnis["zaehl_abweichung"] = None if z is None else abs(z - float(erwartet["anzahl"]))
    return ergebnis


def _woerter(text: str) -> list[str]:
    return re.findall(r"[A-Za-zÄÖÜäöüß0-9]+", text)


def bewerte_text(fall: dict[str, Any], inhalt: str) -> dict[str, Any]:
    pruefungen: dict[str, bool] = {}
    for muster in fall.get("muss", []):
        pruefungen[f"muss:{muster}"] = re.search(muster, inhalt, re.IGNORECASE) is not None
    for muster in fall.get("darf_nicht", []):
        pruefungen[f"darf_nicht:{muster}"] = re.search(muster, inhalt) is None
    woerter = _woerter(inhalt)
    n = len(woerter)
    pruefungen["laenge_min"] = n >= int(fall.get("min_woerter", 0))
    if "max_woerter" in fall:
        pruefungen["laenge_max"] = n <= int(fall["max_woerter"])
    kleinschrift = [w.lower() for w in woerter]
    de = sum(w in _WOERTER_DE for w in kleinschrift) / max(n, 1)
    en = sum(w in _WOERTER_EN for w in kleinschrift) / max(n, 1)
    pruefungen["deutsch"] = n == 0 or (de >= 0.10 and en <= de / 2) or "json_schluessel" in fall
    if "json_schluessel" in fall:
        obj = extrahiere_json(inhalt)
        pruefungen["json_struktur"] = obj is not None and all(k in obj for k in fall["json_schluessel"])
    treffer = sum(pruefungen.values())
    return {"pruefungen": pruefungen, "treffer": treffer, "gesamt": len(pruefungen), "woerter": n}


# ─── Aufrufe ────────────────────────────────────────────────────────────────


def _post(url: str, key: str, payload: dict[str, Any]) -> tuple[dict[str, Any] | None, float, str | None]:
    """POST JSON -> (Antwort, Wandzeit s, Fehlertext). 429 wirft RateLimited."""
    body = json.dumps(payload).encode()
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=CALL_TIMEOUT_S) as resp:  # noqa: S310 - feste URL aus CLI
            data = json.loads(resp.read())
        return data, time.perf_counter() - start, None
    except urllib.error.HTTPError as exc:
        if exc.code == 429:
            raise RateLimited(url) from exc
        detail = exc.read().decode(errors="replace")[:300]
        return None, time.perf_counter() - start, f"HTTP {exc.code}: {detail}"
    except Exception as exc:  # noqa: BLE001 - jeder Netzfehler wird als Messwert protokolliert
        return None, time.perf_counter() - start, f"{type(exc).__name__}: {exc}"


def _bild_teil(pfad: Path) -> dict[str, Any]:
    b64 = base64.b64encode(pfad.read_bytes()).decode()
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}


def rufe_modell(
    proxy: str, key: str, modell: str, content: Any, max_tokens: int, *, seed: int
) -> dict[str, Any]:
    payload = {
        "model": modell,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": TEMPERATURE,
        "seed": seed,
    }
    data, sekunden, fehler = _post(f"{proxy.rstrip('/')}/v1/chat/completions", key, payload)
    if data is None:
        return {"fehler": fehler, "latenz_s": round(sekunden, 2), "inhalt": ""}
    choice = (data.get("choices") or [{}])[0]
    inhalt = (choice.get("message") or {}).get("content") or ""
    usage = data.get("usage") or {}
    return {
        "fehler": None,
        "latenz_s": round(sekunden, 2),
        "inhalt": inhalt,
        "finish_reason": choice.get("finish_reason"),
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
        "modell_antwort": data.get("model"),
    }


def _kosten(modell: str, antwort: dict[str, Any]) -> tuple[float | None, int]:
    """(USD, gewichtete Quota-Tokens) aus der SSOT ovh_pricing — Modell/Alias wie im Proxy."""
    from app.providers.ovh_pricing import billable_tokens, cost_usd

    pt, ct = antwort.get("prompt_tokens", 0), antwort.get("completion_tokens", 0)
    return cost_usd(modell, pt, ct, n_requests=0), billable_tokens(modell, pt, ct)


def messe_fall(proxy: str, key: str, modell: str, fall: dict[str, Any], set_dir: Path, seed: int) -> dict[str, Any]:
    if fall["klasse"] == "text":
        antwort = rufe_modell(proxy, key, modell, fall["prompt"], TEXT_MAX_TOKENS, seed=seed)
        bewertung = bewerte_text(fall, antwort["inhalt"]) if not antwort["fehler"] else None
    else:
        teile: list[dict[str, Any]] = [{"type": "text", "text": fall["prompt"]}]
        teile.extend(_bild_teil(set_dir / name) for name in fall["bilder"])
        antwort = rufe_modell(proxy, key, modell, teile, VISION_MAX_TOKENS, seed=seed)
        bewertung = bewerte_vision(fall["erwartet"], antwort["inhalt"]) if not antwort["fehler"] else None
    usd, quota = _kosten(modell, antwort)
    inhalt = antwort["inhalt"]
    # Nenner je Fall: ein fehlgeschlagener Aufruf zaehlt als Totalverlust, nie als "nichts gemessen".
    soll = bewerte_text(fall, "")["gesamt"] if fall["klasse"] == "text" else len(fall["erwartet"])
    return {
        "felder_soll": soll,
        "fall": fall["id"],
        "klasse": fall["klasse"],
        "latenz_s": antwort["latenz_s"],
        "fehler": antwort["fehler"],
        "finish_reason": antwort.get("finish_reason"),
        "think_leak": bool(THINK_MARKER.search(inhalt)),
        "leer": not inhalt.strip(),
        "abgeschnitten": antwort.get("finish_reason") == "length",
        "prompt_tokens": antwort.get("prompt_tokens", 0),
        "completion_tokens": antwort.get("completion_tokens", 0),
        "kosten_usd": usd,
        "quota_tokens": quota,
        "bewertung": bewertung,
        "antwort_gekuerzt": inhalt[:600],
    }


def lade_faelle(klassen: list[str], set_dir: Path | None, n: int) -> list[dict[str, Any]]:
    faelle: list[dict[str, Any]] = []
    if "vision" in klassen:
        if set_dir is None or not (set_dir / "manifest.json").is_file():
            raise SystemExit("Vision-Set fehlt: erst `erzeuge --set DIR`")
        manifest = json.loads((set_dir / "manifest.json").read_text(encoding="utf-8"))
        for klasse in VISION_KLASSEN:
            faelle.extend([f for f in manifest if f["klasse"] == klasse][:n])
    if "text" in klassen:
        faelle.extend({**f, "klasse": "text"} for f in TEXT_FAELLE[:n])
    return faelle


def _perzentil(werte: list[float], p: float) -> float | None:
    if not werte:
        return None
    s = sorted(werte)
    return round(s[min(len(s) - 1, math.ceil(p * len(s)) - 1)], 2)


def verdichte(messungen: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate je Klasse + gesamt: Treffer, Latenz p50/p95, Leaks, Verbrauch."""
    def agg(ms: list[dict[str, Any]]) -> dict[str, Any]:
        ok = [m for m in ms if not m["fehler"]]
        treffer = sum(m["bewertung"]["treffer"] for m in ok if m["bewertung"])
        erwartet_gesamt = sum(m["felder_soll"] for m in ms)
        lat = [m["latenz_s"] for m in ms]
        usd = [m["kosten_usd"] for m in ms if m["kosten_usd"] is not None]
        return {
            "faelle": len(ms),
            "aufruf_fehler": len(ms) - len(ok),
            "feldtreffer": round(treffer / erwartet_gesamt, 4) if erwartet_gesamt else None,
            "treffer": treffer,
            "felder_gesamt": erwartet_gesamt,
            "latenz_p50_s": _perzentil(lat, 0.5),
            "latenz_p95_s": _perzentil(lat, 0.95),
            "latenz_mittel_s": round(statistics.fmean(lat), 2) if lat else None,
            "ueber_timeout": sum(1 for x in lat if x > KONSUMENTEN_TIMEOUT_S),
            "think_leak": sum(m["think_leak"] for m in ms),
            "leer": sum(m["leer"] for m in ms),
            "abgeschnitten": sum(m["abgeschnitten"] for m in ms),
            "prompt_tokens": sum(m["prompt_tokens"] for m in ms),
            "completion_tokens": sum(m["completion_tokens"] for m in ms),
            "kosten_usd": round(sum(usd), 5),
            "quota_tokens": sum(m["quota_tokens"] for m in ms),
        }

    klassen = sorted({m["klasse"] for m in messungen})
    out = {k: agg([m for m in messungen if m["klasse"] == k]) for k in klassen}
    out["_gesamt"] = agg(messungen)
    zaehl = [
        m["bewertung"]["zaehl_abweichung"]
        for m in messungen
        if m["klasse"] == "zaehlen" and m["bewertung"] and m["bewertung"].get("zaehl_abweichung") is not None
    ]
    if "zaehlen" in out:
        out["zaehlen"]["mittlere_abweichung"] = round(statistics.fmean(zaehl), 2) if zaehl else None
        out["zaehlen"]["exakt"] = sum(1 for z in zaehl if z == 0)
        out["zaehlen"]["innerhalb_1"] = sum(1 for z in zaehl if z <= 1)
    return out


def _git_sha() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True
        ).stdout.strip()
    except Exception:  # noqa: BLE001 - nur Metadatum
        return "unbekannt"


# ─── Befehle ────────────────────────────────────────────────────────────────


def cmd_erzeuge(args: argparse.Namespace) -> int:
    import ovh_eval_set

    out = Path(args.set)
    out.mkdir(parents=True, exist_ok=True)
    manifest = ovh_eval_set.build_vision_set(out, seed=args.seed, n_per_class=args.n)
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(manifest)} Faelle -> {out}")
    return 0


def cmd_probe(args: argparse.Namespace) -> int:
    """Vision-Faehigkeit je Modell mit einem echten Bild-Call direkt gegen OVH (kein Raten aus dem Namen)."""
    import ovh_eval_set

    key = os.environ.get("OVH_API_KEY", "")
    if not key:
        print("OVH_API_KEY fehlt", file=sys.stderr)
        return 3
    scratch = Path(args.set)
    scratch.mkdir(parents=True, exist_ok=True)
    fall = ovh_eval_set.kleinbild_probe(scratch)
    teile = [{"type": "text", "text": fall["prompt"]}, *(_bild_teil(scratch / b) for b in fall["bilder"])]
    ergebnis = []
    for modell in args.modelle.split(","):
        antwort = rufe_modell(OVH_BASE_URL.removesuffix("/v1"), key, modell, teile, 6000, seed=1121)
        bew = None if antwort["fehler"] else bewerte_vision(fall["erwartet"], antwort["inhalt"])
        ergebnis.append(
            {
                "modell": modell,
                "akzeptiert_bild": antwort["fehler"] is None,
                "fehler": antwort["fehler"],
                "latenz_s": antwort["latenz_s"],
                "finish_reason": antwort.get("finish_reason"),
                "erwartet_anzahl": fall["erwartet"]["anzahl"],
                "treffer": None if bew is None else bew["treffer"],
                "antwort_gekuerzt": antwort["inhalt"][:200],
            }
        )
    print(json.dumps(ergebnis, ensure_ascii=False, indent=1))
    return 0


def cmd_lauf(args: argparse.Namespace) -> int:
    key = os.environ.get("ORKOPROX_API_KEY", "")
    klassen = args.klassen.split(",")
    faelle = lade_faelle(klassen, Path(args.set) if args.set else None, args.n)
    set_dir = Path(args.set) if args.set else Path(".")
    modelle = args.modelle.split(",")
    abbruch: list[str] = []

    def je_modell(modell: str) -> dict[str, Any]:
        messungen = []
        for i, fall in enumerate(faelle):
            if abbruch:
                break
            try:
                m = messe_fall(args.proxy, key, modell, fall, set_dir, seed=args.seed + i)
            except RateLimited:
                abbruch.append(modell)
                break
            messungen.append(m)
            print(f"[{modell}] {fall['id']} {m['latenz_s']}s {'FEHLER ' + str(m['fehler'])[:80] if m['fehler'] else ''}", flush=True)
        return {"messungen": messungen, "aggregat": verdichte(messungen) if messungen else {}}

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(modelle)) as pool:
        ergebnisse = dict(zip(modelle, pool.map(je_modell, modelle), strict=True))

    manifest_hash = hashlib.sha256(json.dumps([f["id"] for f in faelle]).encode()).hexdigest()[:16]
    dokument = {
        "stufe": args.stufe,
        "zeitpunkt_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "repo_sha": _git_sha(),
        "proxy": args.proxy,
        "parameter": {
            "temperature": TEMPERATURE,
            "vision_max_tokens": VISION_MAX_TOKENS,
            "text_max_tokens": TEXT_MAX_TOKENS,
            "seed_start": args.seed,
            "n_je_klasse": args.n,
            "konsumenten_timeout_s": KONSUMENTEN_TIMEOUT_S,
        },
        "faelle_hash": manifest_hash,
        "prompts": {f["id"]: hashlib.sha256(f["prompt"].encode()).hexdigest()[:12] for f in faelle},
        "abbruch_429": abbruch,
        "ergebnisse": ergebnisse,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dokument, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"-> {out}")
    for modell, erg in ergebnisse.items():
        g = erg["aggregat"].get("_gesamt", {})
        print(
            f"{modell}: treffer={g.get('feldtreffer')} p50={g.get('latenz_p50_s')} p95={g.get('latenz_p95_s')} "
            f"leak={g.get('think_leak')} leer={g.get('leer')} len={g.get('abgeschnitten')} usd={g.get('kosten_usd')}"
        )
    return 4 if abbruch else 0


def baue_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("erzeuge")
    e.add_argument("--set", required=True)
    e.add_argument("--seed", type=int, default=1121)
    e.add_argument("--n", type=int, default=10)
    e.set_defaults(fn=cmd_erzeuge)
    pr = sub.add_parser("probe")
    pr.add_argument("--modelle", required=True)
    pr.add_argument("--set", required=True, help="Scratch-Verzeichnis fuer das Probe-Bild")
    pr.set_defaults(fn=cmd_probe)
    lauf = sub.add_parser("lauf")
    lauf.add_argument("--proxy", required=True)
    lauf.add_argument("--stufe", required=True, choices=["baseline", "kandidat", "nachher"])
    lauf.add_argument("--modelle", required=True)
    lauf.add_argument("--klassen", default="vision,text")
    lauf.add_argument("--set")
    lauf.add_argument("--out", required=True)
    lauf.add_argument("--n", type=int, default=10)
    lauf.add_argument("--seed", type=int, default=1121)
    lauf.set_defaults(fn=cmd_lauf)
    return p


def main(argv: list[str] | None = None) -> int:
    args = baue_parser().parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
