"""Qwen3Guard wird bei OVH ab 2026-12-10 abgerechnet (OVH-Mail 2026-11-10).

Fachliche Erwartung: vor dem Stichtag bleibt der Guard kostenlos (das ist dann
wahr), ab dem Stichtag rechnet cost_usd() den angekuendigten EUR-Preis — nie
still 0.0. Die Zuordnung 0.01 -> 0.6B / 0.10 -> 8B ist eine ANNAHME (siehe
OVH_ANNOUNCED_PRICES) und hier als solche festgeschrieben.
"""

from __future__ import annotations

from datetime import date

import pytest

from app.providers import ovh_pricing
from app.providers.ovh_pricing import (
    OVH_ANNOUNCED_PRICES,
    USD_TO_EUR,
    billable_tokens,
    cost_eur,
    cost_usd,
    effective_pricing_table,
    token_weight,
)

VOR = date(2026, 12, 9)
STICHTAG = date(2026, 12, 10)
GUARD_KLEIN = "Qwen3Guard-Gen-0.6B"
GUARD_GROSS = "Qwen3Guard-Gen-8B"


@pytest.mark.parametrize("model", [GUARD_KLEIN, GUARD_GROSS])
def test_guard_vor_stichtag_kostenlos(model: str) -> None:
    assert cost_usd(model, 1_000_000, 1_000_000, on=VOR) == 0.0
    assert token_weight(model, on=VOR) == 0.0
    assert billable_tokens(model, 1_000_000, 1_000_000, on=VOR) == 0


def test_guard_klein_ab_stichtag_eine_million_token_kostet_ein_cent_eur() -> None:
    # 1M prompt-Token Qwen3Guard-Gen-0.6B = 0,01 EUR
    assert cost_eur(GUARD_KLEIN, 1_000_000, 0, n_requests=0, on=STICHTAG) == pytest.approx(0.01)
    assert cost_usd(GUARD_KLEIN, 1_000_000, 0, n_requests=0, on=STICHTAG) == pytest.approx(0.01 / USD_TO_EUR)


def test_guard_gross_ab_stichtag_eine_million_token_kostet_zehn_cent_eur() -> None:
    assert cost_eur(GUARD_GROSS, 0, 1_000_000, n_requests=0, on=STICHTAG) == pytest.approx(0.10)


def test_guard_typischer_avi_call_konkreter_betrag() -> None:
    # Pre (0.6B): 500 Eingabe-Token + 50 Ausgabe; Post (8B): 800 + 50.
    pre = cost_eur(GUARD_KLEIN, 500, 50, on=STICHTAG)
    post = cost_eur(GUARD_GROSS, 800, 50, on=STICHTAG)
    assert pre == pytest.approx(550 * 0.01 / 1_000_000)
    assert post == pytest.approx(850 * 0.10 / 1_000_000)
    assert pre + post > 0.0


def test_guard_gewicht_ab_stichtag_aus_preis_abgeleitet() -> None:
    # weight = max(prompt, completion) USD/Token / Anker (0.31 USD/M)
    assert token_weight(GUARD_KLEIN, on=STICHTAG) == pytest.approx(0.01 / USD_TO_EUR / 0.31)
    assert token_weight(GUARD_GROSS, on=STICHTAG) == pytest.approx(0.10 / USD_TO_EUR / 0.31)
    assert billable_tokens(GUARD_GROSS, 1_000_000, 0, on=STICHTAG) == round(1_000_000 * 0.10 / USD_TO_EUR / 0.31)


def test_nicht_betroffene_modelle_unveraendert() -> None:
    assert cost_usd("Mistral-Small-3.2-24B-Instruct-2506", 1_000_000, 0, n_requests=0, on=STICHTAG) == pytest.approx(0.10)
    assert token_weight("Mistral-Small-3.2-24B-Instruct-2506", on=STICHTAG) == 1.0


def test_effective_pricing_table_fuer_drift_wache() -> None:
    assert effective_pricing_table(on=VOR)[GUARD_GROSS]["prompt"] == 0.0
    assert effective_pricing_table(on=STICHTAG)[GUARD_GROSS]["prompt"] == pytest.approx(0.10 / USD_TO_EUR / 1e6)


def test_sabotage_ohne_ueberlagerung_waere_guard_stumm_null(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sabotage-Probe: ohne OVH_ANNOUNCED_PRICES bucht der Guard ab Stichtag 0.0 — Test rot."""
    monkeypatch.setattr(ovh_pricing, "OVH_ANNOUNCED_PRICES", {})
    assert cost_eur(GUARD_GROSS, 800, 50, on=STICHTAG) == 0.0  # genau der stille Nullpreis
    assert OVH_ANNOUNCED_PRICES  # Original-Tabelle (Import-Referenz) ist nicht leer
