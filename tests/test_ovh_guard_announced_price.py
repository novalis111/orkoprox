"""Qwen3Guard is billed by OVH from 2026-12-10.

Before that date the guard stays free (which is then true); from the date on
cost_usd() charges the announced price, never a silent 0.0. Values from the OVH
live catalog: 0.6B 0.01 USD, 8B 0.12 USD per 1M input tokens, output free.
"""

from __future__ import annotations

from datetime import date

import pytest

from app.providers import ovh_pricing
from app.providers.ovh_pricing import (
    OVH_ANNOUNCED_PRICES,
    USD_TO_EUR,
    OVH_MODEL_PRICING_USD,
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


def test_guard_klein_ab_stichtag_eine_million_eingabe_token_kostet_ein_cent_usd() -> None:
    assert cost_usd(GUARD_KLEIN, 1_000_000, 0, n_requests=0, on=STICHTAG) == pytest.approx(0.01)
    assert cost_eur(GUARD_KLEIN, 1_000_000, 0, n_requests=0, on=STICHTAG) == pytest.approx(0.01 * USD_TO_EUR)


def test_guard_gross_ab_stichtag_eine_million_eingabe_token_kostet_zwoelf_cent_usd() -> None:
    assert cost_usd(GUARD_GROSS, 1_000_000, 0, n_requests=0, on=STICHTAG) == pytest.approx(0.12)


@pytest.mark.parametrize("model", [GUARD_KLEIN, GUARD_GROSS])
def test_guard_ausgabe_token_kostenlos(model: str) -> None:
    assert cost_usd(model, 0, 1_000_000, n_requests=0, on=STICHTAG) == 0.0


def test_guard_typischer_assistant_call_konkreter_betrag() -> None:
    # Pre (0.6B): 500 Eingabe-Token + 50 Ausgabe; Post (8B): 800 + 50.
    pre = cost_usd(GUARD_KLEIN, 500, 50, on=STICHTAG)
    post = cost_usd(GUARD_GROSS, 800, 50, on=STICHTAG)
    assert pre == pytest.approx(500 * 0.01 / 1_000_000)
    assert post == pytest.approx(800 * 0.12 / 1_000_000)


def test_guard_gewicht_ab_stichtag_aus_preis_abgeleitet() -> None:
    # weight = max(prompt, completion) USD/Token / Anker (0.31 USD/M)
    assert token_weight(GUARD_KLEIN, on=STICHTAG) == pytest.approx(0.01 / 0.31)
    assert token_weight(GUARD_GROSS, on=STICHTAG) == pytest.approx(0.12 / 0.31)
    assert billable_tokens(GUARD_GROSS, 1_000_000, 0, on=STICHTAG) == round(1_000_000 * 0.12 / 0.31)


def test_nicht_betroffene_modelle_unveraendert() -> None:
    assert cost_usd("Mistral-Small-3.2-24B-Instruct-2506", 1_000_000, 0, n_requests=0, on=STICHTAG) == pytest.approx(0.10)
    assert token_weight("Mistral-Small-3.2-24B-Instruct-2506", on=STICHTAG) == 1.0


def test_effective_pricing_table_fuer_drift_wache() -> None:
    assert effective_pricing_table(on=VOR)[GUARD_GROSS]["prompt"] == 0.0
    assert effective_pricing_table(on=STICHTAG)[GUARD_GROSS]["prompt"] == pytest.approx(0.12 / 1e6)


def test_sabotage_ohne_ueberlagerung_waere_guard_stumm_null(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sabotage test: without OVH_ANNOUNCED_PRICES the guard books 0.0 from the date — test red."""
    monkeypatch.setattr(ovh_pricing, "OVH_ANNOUNCED_PRICES", {})
    assert cost_eur(GUARD_GROSS, 800, 50, on=STICHTAG) == 0.0  # exactly the silent zero price
    assert OVH_MODEL_PRICING_USD[GUARD_GROSS]["prompt"] == 0.0
    assert OVH_ANNOUNCED_PRICES  # the original table (import reference) is not empty
