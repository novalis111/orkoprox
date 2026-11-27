"""Bewertungslogik der Golden-Eval (scripts/ovh_eval.py): deterministisch, ohne Netz."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_SKRIPT = Path(__file__).resolve().parent.parent / "scripts" / "ovh_eval.py"
_spec = importlib.util.spec_from_file_location("ovh_eval", _SKRIPT)
assert _spec and _spec.loader
ovh_eval = importlib.util.module_from_spec(_spec)
sys.modules["ovh_eval"] = ovh_eval
_spec.loader.exec_module(ovh_eval)


def test_extrahiere_json_aus_codezaun_und_fliesstext() -> None:
    antwort = 'Hier:\n```json\n{"netto": "1.234,56", "n": {"a": 1}}\n```\nFertig.'
    assert ovh_eval.extrahiere_json(antwort) == {"netto": "1.234,56", "n": {"a": 1}}
    assert ovh_eval.extrahiere_json("kein json {kaputt") is None


@pytest.mark.parametrize(
    ("feld", "soll", "ist", "erwartet"),
    [
        ("netto", "1.234,56", "1234.56", True),
        ("netto", "1.234,56", "1.234,56 EUR", True),
        ("netto", "1.234,56", "1.234,65", False),
        ("brutto", "99,00", "99", True),
        ("iban", "DE12 3456 7890 1234 5678 90", "de12345678901234567890", True),
        ("anzahl", "12", 12, True),
        ("anzahl", "12", "13", False),
        ("datum", "03.04.2026", "3.4.2026", False),
        ("datum", "03.04.2026", "03.04.2026", True),
        ("kunde", "Anna Mueller", None, False),
    ],
)
def test_feld_trifft(feld: str, soll: str, ist: object, erwartet: bool) -> None:
    assert ovh_eval.feld_trifft(feld, soll, ist) is erwartet


def test_bewerte_vision_zaehlt_treffer_und_zaehlfehler() -> None:
    erg = ovh_eval.bewerte_vision({"anzahl": "12"}, '{"anzahl": 14}')
    assert erg["treffer"] == 0
    assert erg["zaehl_abweichung"] == 2.0
    erg = ovh_eval.bewerte_vision({"kunde": "Anna", "betrag": "123,50"}, '{"kunde": "Anna", "betrag": "123.50 EUR"}')
    assert (erg["treffer"], erg["gesamt"]) == (2, 2)
    assert ovh_eval.bewerte_vision({"kunde": "Anna"}, "keine Json-Antwort")["json_ok"] is False


def test_bewerte_text_pflicht_und_verbot() -> None:
    fall = {"muss": ["49,90"], "darf_nicht": [r"\bdu\b"], "min_woerter": 5}
    gut = "Sehr geehrter Kunde, wir erstatten Ihnen 49,90 Euro und bedauern den Vorfall sehr."
    schlecht = "Hallo, du bekommst bald dein Geld zurueck und das ist ein guter Tag fuer alle."
    assert ovh_eval.bewerte_text(fall, gut)["treffer"] == ovh_eval.bewerte_text(fall, gut)["gesamt"]
    erg = ovh_eval.bewerte_text(fall, schlecht)
    assert erg["pruefungen"]["muss:49,90"] is False
    assert erg["pruefungen"]["darf_nicht:\\bdu\\b"] is False


def test_text_nenner_ist_fuer_leere_antwort_gleich_gross() -> None:
    """Ein fehlgeschlagener Aufruf muss denselben Nenner haben wie ein erfolgreicher (nie schoengerechnet)."""
    for fall in ovh_eval.TEXT_FAELLE:
        assert ovh_eval.bewerte_text(fall, "")["gesamt"] == ovh_eval.bewerte_text(fall, "x " * 600)["gesamt"]


def test_verdichte_fehler_zaehlt_als_verlust_und_leak_wird_gezaehlt() -> None:
    def messung(**kw: object) -> dict[str, object]:
        basis = {
            "klasse": "beleg_dicht", "latenz_s": 10.0, "fehler": None, "think_leak": False, "leer": False,
            "abgeschnitten": False, "prompt_tokens": 100, "completion_tokens": 50, "kosten_usd": 0.001,
            "quota_tokens": 10, "felder_soll": 4, "bewertung": {"treffer": 4, "gesamt": 4},
        }
        return {**basis, **kw}

    ms = [
        messung(),
        messung(fehler="HTTP 500", bewertung=None, latenz_s=80.0),
        messung(think_leak=True, bewertung={"treffer": 2, "gesamt": 4}),
    ]
    agg = ovh_eval.verdichte(ms)["beleg_dicht"]
    assert agg["feldtreffer"] == round(6 / 12, 4)  # 4 + 0 (Fehler) + 2 von 12
    assert agg["think_leak"] == 1
    assert agg["aufruf_fehler"] == 1
    assert agg["ueber_timeout"] == 1  # 80 s > 75 s
    assert agg["latenz_p95_s"] == 80.0
