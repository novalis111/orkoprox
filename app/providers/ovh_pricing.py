# AUDITED-2026-11-27 (orkoprox-ovh-eol-vision-x-migration-1121): Tiefen-Audit, Datei vollstaendig gelesen.
"""OVH AI Endpoints — statische Pricing-Map + Cost-Berechnung.

Daten gepullt 2026-05-04 von `GET /v1/models` (anonymous lesbar) plus
Audio-Pricing (`audio_seconds`-Achse) aus echter OVH-Rechnung 2026-05-05.

Preise intern in **USD pro Einheit** (Token bzw. Audio-Sekunde).
OVH-Account-Billing in EUR — wir konvertieren beim Header-Output mit
USD_TO_EUR (statischer Wert).

WICHTIG — OVH-API-Inkonsistenz fuer Audio:
Der `/v1/models`-Endpoint zeigt fuer Whisper `prompt=0, completion=0`,
aber die echte Rechnung listet eine separate Achse
`whisper-large-v3-turbo-seconds` mit ~0.0000199 EUR/sec. Audio-Preise
sind also NICHT aus der Models-API ableitbar — wir tracken sie hier
manuell und korrigieren nach jeder OVH-Rechnung.

Abgleich: `scripts/ovh_modell_drift.py` prueft Namen und Token-Preise gegen
`/v1/models` (`--fix-vorschlag` gibt den Diff). Audio-Preise muessen separat
aus der monatlichen OVH-Rechnung in `OVH_AUDIO_PRICING_USD` nachgepflegt werden.

Pricing-Schema:
- prompt:              USD/Token (Input)
- completion:          USD/Token (Output)
- image:               USD/Image
- request:             USD/Request
- audio_seconds:       USD/Audio-Sekunde (NUR Whisper, NICHT in /v1/models)

Provenance:
- 2026-05-04 OVH switch, schema extended with image + request axes
- 2026-05-05 audio_seconds axis + real Whisper prices from OVH invoice
- 2026-10-16 Katalog an die OVH-Live-Liste angeglichen: Qwen3-32B, Llama-3.1-8B,
  Mistral-7B-v0.3 und Qwen3-Coder-30B sind bei OVH entfernt (Nachfolger in
  app/providers/ovh_catalog.py). Abgleich ab jetzt automatisch durch
  scripts/ovh_modell_drift.py (Preise und Namen gegen GET /v1/models).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, date, datetime
from threading import Lock
from typing import Final

from app.providers.ovh_catalog import find_deprecated_model

logger = logging.getLogger(__name__)
_unpriced_warning_lock = Lock()
_warned_unpriced_models: set[str] = set()

# Preise: USD pro einzelnem Token (oder pro Image bei `image`-Cost-Modellen).
# Entspricht $/1e6 fuer "pro 1M tokens".
# Beispiel: Mistral-Nemo prompt=0.00000014 USD/token = $0.14/M Tokens.
OVH_MODEL_PRICING_USD: Final[dict[str, dict[str, float]]] = {
    # 2026-12-14 Neuzugang bei OVH (Drift-Wache)
    "Olala-v1.0-mini-7A1B": {
        "prompt": 0.0, "completion": 0.0,
        "image": 0.0, "request": 0.0,
    },
    # 2026-12-14 Neuzugang bei OVH (Drift-Wache)
    "Olala-v1.0-summarise": {
        "prompt": 0.0, "completion": 0.0,
        "image": 0.0, "request": 0.0,
    },
    # 2026-12-14 Neuzugang bei OVH (Drift-Wache)
    "Olala-v1.0-translate": {
        "prompt": 0.0, "completion": 0.0,
        "image": 0.0, "request": 0.0,
    },
    # 2026-12-14 Neuzugang bei OVH (Drift-Wache)
    "clef-flash": {
        "prompt": 0.00000004, "completion": 0.0,
        "image": 0.0, "request": 0.0,
    },
    # 2026-12-14 Neuzugang bei OVH (Drift-Wache)
    "gemma-4-26b-a4b": {
        "prompt": 0.0000001, "completion": 0.00000041,
        "image": 0.0, "request": 0.0,
    },
    # 2026-12-14 Neuzugang bei OVH (Drift-Wache)
    "laguna-xs-2.1": {
        "prompt": 0.00000006, "completion": 0.00000012,
        "image": 0.0, "request": 0.0,
    },
    # 2026-12-14 Neuzugang bei OVH (Drift-Wache)
    "nemotron3-nano-30b": {
        "prompt": 0.00000006, "completion": 0.00000023,
        "image": 0.0, "request": 0.0,
    },
    # 2026-12-14 Neuzugang bei OVH (Drift-Wache)
    "nemotron3-omni-30b": {
        "prompt": 0.00000019, "completion": 0.00000057,
        "image": 0.0, "request": 0.0,
    },
    # 2026-12-14 Neuzugang bei OVH (Drift-Wache)
    "qwen3.6-35b-a3b": {
        "prompt": 0.0000002, "completion": 0.00000133,
        "image": 0.0, "request": 0.0,
    },
    # 2026-12-14 Neuzugang bei OVH (Drift-Wache)
    "solaria-3": {
        "prompt": 0.0, "completion": 0.0,
        "image": 0.0, "request": 0.0,
    },
    "Mistral-Small-3.2-24B-Instruct-2506": {
        "prompt": 0.0000001, "completion": 0.00000031,
        "image": 0.0, "request": 0.0,
    },
    "Meta-Llama-3_3-70B-Instruct": {
        "prompt": 0.00000074, "completion": 0.00000074,
        "image": 0.0, "request": 0.0,
    },
    "Qwen3.5-9B": {
        "prompt": 0.00000012, "completion": 0.00000018,
        "image": 0.0, "request": 0.0,
    },
    # 2026-07-19 nachgepflegt (Owner-Direktive: OVH-Passthrough fuer neue
    # Modelle). Qwen3.5-397B-A17B: $0.71/M prompt + $4.25/M completion.
    "Qwen3.5-397B-A17B": {
        "prompt": 0.00000071, "completion": 0.00000425,
        "image": 0.0, "request": 0.0,
    },
    # 2026-07-19 nachgepflegt. Qwen3.6-27B: $0.47/M prompt + $3.19/M completion.
    "Qwen3.6-27B": {
        "prompt": 0.00000047, "completion": 0.00000319,
        "image": 0.0, "request": 0.0,
    },
    # 2026-09-18 nachgepflegt (Live-Abgleich GET /v1/models). Qwen3.8-27B ist
    # der preisgleiche Nachfolger von Qwen3.6-27B: identisch $0.47/M prompt +
    # $3.19/M completion bei 262k Kontext.
    # ⛔ WARUM SOFORT UND NICHT ERST NACH DER EVALUATION: cost_usd() gibt fuer
    #   ein UNBEKANNTES Modell 0.0 zurueck (s. dort). Ein Aufruf gegen dieses
    #   Modell waere also mit "kostenlos" abgerechnet worden — die Null sieht
    #   plausibel aus und wird nicht untersucht (CLAUDE.md §2, dritter Zustand).
    #   Der Preis gilt unabhaengig davon, ob wir das Modell je als Alias fuehren.
    "Qwen3.8-27B": {
        "prompt": 0.00000047, "completion": 0.00000319,
        "image": 0.0, "request": 0.0,
    },
    "Qwen2.5-VL-72B-Instruct": {
        "prompt": 0.00000101, "completion": 0.00000101,
        "image": 0.0, "request": 0.0,
    },
    # 2026-11-27 (OVH-EOL-Migration, Live-Katalog GET /v1/models): neue Alias-Ziele.
    # qwen3-vl-30b-a3b = vision_x (Nachfolger Qwen2.5-VL-72B), 32k ctx.
    "qwen3-vl-30b-a3b": {
        "prompt": 0.00000015, "completion": 0.00000058,
        "image": 0.0, "request": 0.0,
    },
    # DeepSeek-V4.1-Flash-1017 = xhigh + report (Nachfolger Llama-3.3-70B), 1M ctx.
    "DeepSeek-V4.1-Flash-1017": {
        "prompt": 0.00000031, "completion": 0.00000125,
        "image": 0.0, "request": 0.0,
    },
    "gpt-oss-20b": {
        "prompt": 0.00000005, "completion": 0.00000018,
        "image": 0.0, "request": 0.0,
    },
    "gpt-oss-120b": {
        "prompt": 0.00000009, "completion": 0.00000047,
        "image": 0.0, "request": 0.0,
    },
    # Embeddings
    "bge-m3": {
        "prompt": 0.00000001, "completion": 0.0,
        "image": 0.0, "request": 0.0,
    },
    "bge-multilingual-gemma2": {
        "prompt": 0.00000001, "completion": 0.0,
        "image": 0.0, "request": 0.0,
    },
    "Qwen3-Embedding-8B": {
        "prompt": 0.00000012, "completion": 0.0,
        "image": 0.0, "request": 0.0,
    },
    # Guard-Modelle: bis 2026-12-09 bei OVH kostenlos (Live-Katalog und OVH-Preisseite
    # zeigen 0, gemessen 2026-11-27). Ab 2026-12-10 kostenpflichtig — der Preis steht
    # NICHT hier, sondern datiert in OVH_ANNOUNCED_PRICES (unten): so bleibt der
    # heutige Nullpreis wahr UND kippt am Stichtag ohne Deploy auf den echten Preis.
    # Wer hier eine Zahl eintraegt, bucht die Guards schon vor dem Stichtag.
    "Qwen3Guard-Gen-8B": {
        "prompt": 0.0, "completion": 0.0,
        "image": 0.0, "request": 0.0,
    },
    "Qwen3Guard-Gen-0.6B": {
        "prompt": 0.0, "completion": 0.0,
        "image": 0.0, "request": 0.0,
    },
    # Whisper: Audio-Pricing in OVH_AUDIO_PRICING_USD (separate Achse, nicht
    # in /v1/models gelistet). Token-Felder hier 0, weil Whisper keine
    # Tokens berechnet. Caller MUSS audio_cost_usd() nutzen.
    "whisper-large-v3-turbo": {
        "prompt": 0.0, "completion": 0.0,
        "image": 0.0, "request": 0.0,
    },
    "whisper-large-v3": {
        "prompt": 0.0, "completion": 0.0,
        "image": 0.0, "request": 0.0,
    },
    # Text-to-Speech (NVIDIA Riva): seit 2026-09-18 bei OVH, Preis live 0 (Drift-Wache
    # meldete sie am 2026-10-16 als Neuzugang). Kein Alias, kein Chat-Modell.
    "nvr-tts-de-de": {
        "prompt": 0.0, "completion": 0.0,
        "image": 0.0, "request": 0.0,
    },
    "nvr-tts-en-us": {
        "prompt": 0.0, "completion": 0.0,
        "image": 0.0, "request": 0.0,
    },
    "nvr-tts-es-es": {
        "prompt": 0.0, "completion": 0.0,
        "image": 0.0, "request": 0.0,
    },
    "nvr-tts-it-it": {
        "prompt": 0.0, "completion": 0.0,
        "image": 0.0, "request": 0.0,
    },
    # Image-Generation: aktuell kostenlos (SDXL kostenfrei seit W3-Pre).
    "stable-diffusion-xl-base-v10": {
        "prompt": 0.0, "completion": 0.0,
        "image": 0.0, "request": 0.0,
    },
    "stabilityai/stable-diffusion-xl-base-1.0": {
        "prompt": 0.0, "completion": 0.0,
        "image": 0.0, "request": 0.0,
    },
    "ppl": {
        "prompt": 0.0, "completion": 0.0,
        "image": 0.0, "request": 0.0,
    },
}


@dataclass(frozen=True)
class AnnouncedPrice:
    """Von OVH angekuendigte Preisaenderung mit Stichtag.

    Preise in EUR je 1M Token (so nennt OVH sie), prompt und completion getrennt.
    Gilt ab ``effective_from`` (inklusive); davor gilt der Eintrag in
    ``OVH_MODEL_PRICING_USD``.
    """

    effective_from: date
    prompt_eur_per_m: float
    completion_eur_per_m: float
    source: str


# Angekuendigte Preisaenderungen. ``effective_pricing()`` ueberlagert damit die
# statische Tabelle — ein Aufruf VOR dem Stichtag rechnet weiter mit dem alten
# (wahren) Preis, einer danach mit dem neuen; kein Deploy am Stichtag noetig.
#
# Qwen3Guard (OVH-Mail 2026-11-10): "ab 10.12.2026 abgerechnet, 0,01 / 0,10 EUR je
# Mio Token". ⛔ NICHT GEMESSEN: die Mail nennt die zwei Werte, aber nicht, welcher
# zu 0.6B und welcher zu 8B gehoert; Live-Katalog und OVH-Preisseite zeigen vor dem
# Stichtag 0 fuer beide. Die Zuordnung (0.01 -> 0.6B, 0.10 -> 8B) folgt der
# Modellgroesse und ist eine ANNAHME. Sie wird am 2026-12-10 gegen den Live-Katalog
# geprueft (scripts/ovh_modell_drift.py meldet jede Abweichung als Preis-Drift).
# Mail nennt EUR je M Token; fuer prompt UND completion wird derselbe Wert angesetzt.
_GUARD_PRICE_SOURCE: Final[str] = (
    "OVH-Mail 2026-11-10 (0,01/0,10 EUR je Mio Token ab 2026-12-10); "
    "Zuordnung nach Modellgroesse ANGENOMMEN, nicht von OVH bestaetigt"
)
# 2026-12-14, Pruefung gegen den Live-Katalog: OVH fuehrt beide Guard-Modelle dort weiter
# mit Preis 0. Ob OVH trotzdem seit dem 10.12. berechnet (Katalogfeld haengt nach) oder die
# Ankuendigung verschoben hat, ist NICHT geklaert — das zeigt erst die OVH-Rechnung. Bis dahin
# bleibt die angekuendigte Ueberlagerung stehen (lieber Kontingent zu vorsichtig als Kosten
# uebersehen); die Drift-Wache meldet die Abweichung weiter als Preis-Drift.
OVH_ANNOUNCED_PRICES: Final[dict[str, AnnouncedPrice]] = {
    "Qwen3Guard-Gen-0.6B": AnnouncedPrice(date(2026, 12, 10), 0.01, 0.01, _GUARD_PRICE_SOURCE),
    "Qwen3Guard-Gen-8B": AnnouncedPrice(date(2026, 12, 10), 0.10, 0.10, _GUARD_PRICE_SOURCE),
}


def _today_utc() -> date:
    return datetime.now(UTC).date()


def effective_pricing(model: str, *, on: date | None = None) -> dict[str, float] | None:
    """Preiszeile des Modells am Tag ``on`` (Default: heute, UTC), None wenn unbekannt.

    Ueberlagert ``OVH_MODEL_PRICING_USD`` mit ``OVH_ANNOUNCED_PRICES``, sobald der
    Stichtag erreicht ist. EUR -> USD ueber ``USD_TO_EUR`` (statischer Wert).
    """
    pricing_model = resolve_pricing_model(model)
    base = OVH_MODEL_PRICING_USD.get(pricing_model)
    if base is None:
        return None
    announced = OVH_ANNOUNCED_PRICES.get(pricing_model)
    if announced is None or (on or _today_utc()) < announced.effective_from:
        return base
    return {
        **base,
        "prompt": announced.prompt_eur_per_m / USD_TO_EUR / 1_000_000,
        "completion": announced.completion_eur_per_m / USD_TO_EUR / 1_000_000,
    }


def effective_pricing_table(*, on: date | None = None) -> dict[str, dict[str, float]]:
    """Die komplette Preistabelle am Tag ``on`` (fuer die Drift-Wache)."""
    table: dict[str, dict[str, float]] = {}
    for name in OVH_MODEL_PRICING_USD:
        row = effective_pricing(name, on=on)
        if row is not None:
            table[name] = dict(row)
    return table


# Audio-Pricing (USD pro Audio-Sekunde).
# Quelle: OVH-Rechnung 2026-05-05.
# Rückrechnung:
#   whisper-large-v3-turbo: 503 sec → 0,01 EUR
#                        ⇒ 0.0000199 EUR/sec
#                        ⇒ ~0.0000216 USD/sec (bei 1 EUR = 1.087 USD)
# whisper-large-v3 (full) hatte in der Stichprobe nur 4 Sekunden,
# gerundet 0,00 EUR — als konservativer Schaetzwert 4x turbo, da
# v3-full in Bench ~3-5x langsamer/teurer als v3-turbo ist.
# WICHTIG: Bei jeder OVH-Rechnung gegenpruefen + ggf. korrigieren.
OVH_AUDIO_PRICING_USD: Final[dict[str, float]] = {
    "whisper-large-v3-turbo": 0.0000216,  # ~0.078 USD/h
    "whisper-large-v3": 0.0000864,        # ~0.311 USD/h (Schaetzwert 4x turbo)
}


# Pricing darf nicht davon abhaengen, ob ein Caller schon den Router-Resolve
# durchlaufen hat. Live-Befund 2026-05-06: Alias-Calls koennen sonst Tokens
# zaehlen, aber `cost_micro_usd` bleibt 0.
OVH_PRICING_MODEL_ALIASES: Final[dict[str, str]] = {
    "xhigh": "DeepSeek-V4.1-Flash-1017",
    "high": "Mistral-Small-3.2-24B-Instruct-2506",
    "medium": "Mistral-Small-3.2-24B-Instruct-2506",
    "low": "Mistral-Small-3.2-24B-Instruct-2506",
    "classify": "Mistral-Small-3.2-24B-Instruct-2506",
    "extract": "Mistral-Small-3.2-24B-Instruct-2506",
    "compose": "Mistral-Small-3.2-24B-Instruct-2506",
    "chat": "Mistral-Small-3.2-24B-Instruct-2506",
    "reason": "gpt-oss-120b",
    "report": "DeepSeek-V4.1-Flash-1017",
    "ocr": "Mistral-Small-3.2-24B-Instruct-2506",
    "vision": "Mistral-Small-3.2-24B-Instruct-2506",
    "vision_x": "qwen3-vl-30b-a3b",
    "image": "stable-diffusion-xl-base-v10",
    "voice": "whisper-large-v3-turbo",
    "voice_hq": "whisper-large-v3",
    "reason_lite": "gpt-oss-20b",
    "long_context": "Qwen3.5-9B",
    "reason_mid": "gpt-oss-120b",
}


def resolve_pricing_model(model: str) -> str:
    """Normalize proxy aliases/provider-prefixed IDs to OVH pricing IDs."""
    normalized = (model or "").strip()
    if "/" in normalized:
        maybe_prefix, maybe_model = normalized.split("/", 1)
        if maybe_prefix.lower() == "ovh":
            normalized = maybe_model
    resolved = OVH_PRICING_MODEL_ALIASES.get(normalized.lower(), normalized)
    # Bei OVH entfernte Modelle werden vom Router auf ihren Nachfolger umgeleitet;
    # abgerechnet wird dann der Nachfolger (nicht "unbekannt" -> None).
    retired = find_deprecated_model(resolved)
    return retired.successor if retired is not None else resolved


def _warn_unpriced_model_once(model: str) -> None:
    """Warn once per normalized model without interrupting proxy requests."""
    with _unpriced_warning_lock:
        if model in _warned_unpriced_models:
            return
        _warned_unpriced_models.add(model)
    logger.warning("Preis fuer Modell %s unbekannt — Kosten nicht messbar", model)

# FX-Konversion USD → EUR. Konservativer Statik-Wert. Bei Kursschwankungen
# +/- 5% Toleranz akzeptabel — Token-Metering ist intern, nicht Abrechnung.
USD_TO_EUR: Final[float] = 0.92


def cost_usd(
    model: str,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    *,
    n_images: int = 0,
    n_requests: int = 1,
    on: date | None = None,
) -> float | None:
    """Berechnet die OVH-Kosten in USD fuer einen Inference-Call.

    Deckt alle 4 OVH-Cost-Achsen ab (prompt, completion, image, request).
    Aktuell sind image+request bei OVH meist 0, aber das Schema ist
    aktiv-ready fuer zukuenftige OVH-Pricing-Updates.

    Args:
        model: OVH-Modell-ID (z.B. "Mistral-Small-3.2-24B-Instruct-2506").
        prompt_tokens: Input-Tokens (Default 0 — bei Image-Gen typischerweise 0).
        completion_tokens: Output-Tokens (Default 0).
        n_images: Anzahl generierter Bilder (Default 0). Nur fuer Image-Gen.
        n_requests: Anzahl Requests (Default 1). Wird mit `request`-Cost
                    multipliziert.
        on: Stichtag fuer angekuendigte Preisaenderungen (Default heute, UTC).

    Returns:
        Gesamtkosten in USD. Unbekannte Modelle → None (kein Hard-Fail,
        aber klar von einem echten Nullpreis unterscheidbar).
    """
    pricing_model = resolve_pricing_model(model)
    if not is_priced(pricing_model):
        _warn_unpriced_model_once(pricing_model)
        return None
    pricing = effective_pricing(pricing_model, on=on)
    if pricing is None:
        _warn_unpriced_model_once(pricing_model)
        return None
    return (
        prompt_tokens * pricing["prompt"]
        + completion_tokens * pricing["completion"]
        + n_images * pricing.get("image", 0.0)
        + n_requests * pricing.get("request", 0.0)
    )


def cost_eur(
    model: str,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    *,
    n_images: int = 0,
    n_requests: int = 1,
    on: date | None = None,
) -> float | None:
    """USD-Cost in EUR konvertiert."""
    usd = cost_usd(
        model,
        prompt_tokens,
        completion_tokens,
        n_images=n_images,
        n_requests=n_requests,
        on=on,
    )
    return None if usd is None else usd * USD_TO_EUR


def audio_cost_usd(model: str, duration_seconds: float) -> float:
    """OVH-Kosten in USD fuer Whisper-Transkription (audio_seconds-Achse).

    Audio-Pricing ist NICHT in /v1/models gelistet — Quelle ist die echte
    OVH-Rechnung. Caller (z.B. transcriptions-Endpoint) muessen dies
    statt cost_usd() nutzen, weil prompt/completion-Felder fuer Whisper
    immer 0 sind.

    Args:
        model: Whisper-Modell-ID.
        duration_seconds: Audio-Laenge in Sekunden (kommt aus OVH-Response
                          `data.duration` bei verbose_json).

    Returns:
        Kosten in USD. Unbekanntes Modell → 0.0.
    """
    pricing_model = resolve_pricing_model(model)
    rate = OVH_AUDIO_PRICING_USD.get(pricing_model)
    if rate is None or duration_seconds <= 0:
        return 0.0
    return float(duration_seconds) * rate


def audio_cost_eur(model: str, duration_seconds: float) -> float:
    """Audio-Cost in EUR."""
    return audio_cost_usd(model, duration_seconds) * USD_TO_EUR


def is_priced(model: str) -> bool:
    """True wenn fuer das Modell ein expliziter Preis hinterlegt ist."""
    pricing_model = resolve_pricing_model(model)
    return pricing_model in OVH_MODEL_PRICING_USD or pricing_model in OVH_AUDIO_PRICING_USD


# ---------------------------------------------------------------------------
# Token-Weighting
# ---------------------------------------------------------------------------
# Tenant-Quota wird in "virtuellen Tokens" gefuehrt. Anker = Mistral-Small
# Completion (0.31 USD/M = Faktor 1.0). Teurere Modelle ziehen proportional
# mehr Tokens vom Budget. Header-Format und Limit-Werte bleiben identisch
# zur Pre-Weighting-Welt (kein Cost-Header, KEINE Client-Aenderung noetig).
#
# Faktor-Heuristik: weight = max(prompt_per_token, completion_per_token) / 0.31e-6.
# Audio: USD/sec / 0.31e-6 = virtuelle Tokens/sec.
# Free-Modelle (SDXL): 0.0 → kostenfrei, blockt Quota nicht.
# Guard-Modelle: bis 2026-12-09 0.0, danach aus OVH_ANNOUNCED_PRICES abgeleitet
# (token_weight()) — die Tabelle unten haelt nur den Stand VOR dem Stichtag.

_ANCHOR_USD_PER_TOKEN: Final[float] = 0.00000031  # Mistral-Small Completion = 0.31 USD/M

MODEL_TOKEN_WEIGHT: Final[dict[str, float]] = {
    "Mistral-Nemo-Instruct-2407": 0.5,
    "Mistral-Small-3.2-24B-Instruct-2506": 1.0,  # Anker
    "Meta-Llama-3_3-70B-Instruct": 2.4,
    "Qwen3.5-9B": 0.6,
    "Qwen3.5-397B-A17B": 13.71,  # 2026-07-19: max(0.71,4.25)/M / 0.31 Anker
    "Qwen3.6-27B": 10.29,  # 2026-07-19: max(0.47,3.19)/M / 0.31 Anker
    "Qwen3.8-27B": 10.29,  # 2026-09-18: preisgleich zu 3.6 -> gleiches Gewicht
    "Qwen2.5-VL-72B-Instruct": 3.3,
    "qwen3-vl-30b-a3b": 1.87,  # 2026-11-27: max(0.15,0.58)/M / 0.31 Anker
    "DeepSeek-V4.1-Flash-1017": 4.03,  # 2026-11-27: max(0.31,1.25)/M / 0.31 Anker
    "gpt-oss-20b": 0.6,
    "gpt-oss-120b": 1.5,
    "bge-m3": 0.05,
    "bge-multilingual-gemma2": 0.05,
    "Qwen3-Embedding-8B": 0.4,
    # Guard: Stand vor 2026-12-10 (kostenlos); danach token_weight() -> OVH_ANNOUNCED_PRICES
    "Qwen3Guard-Gen-0.6B": 0.0,
    "Qwen3Guard-Gen-8B": 0.0,
    # Free
    "stable-diffusion-xl-base-v10": 0.0,
    "stabilityai/stable-diffusion-xl-base-1.0": 0.0,
}

# Virtuelle Tokens/Audio-Sekunde = (USD/sec) / (USD/token-Anker).
#   turbo: 0.0000216 / 0.00000031 ≈ 69.7 vTokens/sec
#   v3-full: 0.0000864 / 0.00000031 ≈ 278.7 vTokens/sec
# Sanity: 1 Min turbo ≈ 4.181 vTokens. 1 h turbo ≈ 250.838 vTokens
# (~ 0,072 EUR — entspricht ~250k Mistral-Small-Output-Tokens, was
# inhaltlich ein 200-300-Seiten-Roman waere. Faire Quota-Achse.)
AUDIO_TOKEN_WEIGHT_PER_SEC: Final[dict[str, float]] = {
    "whisper-large-v3-turbo": 69.7,
    "whisper-large-v3": 278.7,
}


def token_weight(model: str, *, on: date | None = None) -> float:
    """Quota-Gewicht des Modells am Tag ``on`` (Default heute, UTC).

    Statisches Gewicht aus ``MODEL_TOKEN_WEIGHT``; ab dem Stichtag einer
    angekuendigten Preisaenderung (``OVH_ANNOUNCED_PRICES``) nach derselben
    Heuristik wie die Tabelle abgeleitet: max(prompt, completion) / Anker.
    Unbekannte Modelle: 1.0 (konservativ).
    """
    pricing_model = resolve_pricing_model(model)
    announced = OVH_ANNOUNCED_PRICES.get(pricing_model)
    if announced is not None and (on or _today_utc()) >= announced.effective_from:
        pricing = effective_pricing(pricing_model, on=on)
        if pricing is not None:
            return max(pricing["prompt"], pricing["completion"]) / _ANCHOR_USD_PER_TOKEN
    return MODEL_TOKEN_WEIGHT.get(pricing_model, 1.0)


def billable_tokens(
    model: str,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    audio_seconds: float = 0.0,
    *,
    on: date | None = None,
) -> int:
    """Gewichtete Tokens fuer Quota-Tracking.

    Tenant sieht weiter Tokens — teurere Modelle ziehen aber proportional
    mehr aus seinem Budget. Anker = Mistral-Small (1.0). Llama-70B = 2.4×,
    Qwen2.5-VL = 3.3×, Whisper-turbo = 0.07/sec (peanuts), kostenlose
    Modelle (Guard, SDXL) = 0×.

    Unbekannte Modelle: weight=1.0 (konservativ — eher mehr ziehen als zu
    wenig, damit ein neuer OVH-Eintrag nicht silent das Budget umgeht).

    Args:
        model: Modell-ID (Original, NICHT aufgeloeste OpenAI-Compat-ID).
        prompt_tokens: Eingabe-Tokens.
        completion_tokens: Ausgabe-Tokens.
        audio_seconds: Audio-Laenge bei Whisper-Calls.

    Returns:
        Gewichtete (virtuelle) Token-Anzahl, mindestens 0. Bei reinen
        Free-Modellen ohne Audio: 0.
    """
    pricing_model = resolve_pricing_model(model)
    w = token_weight(pricing_model, on=on)
    audio_w = AUDIO_TOKEN_WEIGHT_PER_SEC.get(pricing_model, 0.0)
    weighted = (prompt_tokens + completion_tokens) * w + audio_seconds * audio_w
    if weighted <= 0:
        return 0
    return int(round(weighted))


__all__ = [
    "AUDIO_TOKEN_WEIGHT_PER_SEC",
    "MODEL_TOKEN_WEIGHT",
    "OVH_ANNOUNCED_PRICES",
    "OVH_AUDIO_PRICING_USD",
    "OVH_MODEL_PRICING_USD",
    "OVH_PRICING_MODEL_ALIASES",
    "USD_TO_EUR",
    "AnnouncedPrice",
    "audio_cost_eur",
    "audio_cost_usd",
    "billable_tokens",
    "cost_eur",
    "cost_usd",
    "effective_pricing",
    "effective_pricing_table",
    "is_priced",
    "resolve_pricing_model",
    "token_weight",
]
