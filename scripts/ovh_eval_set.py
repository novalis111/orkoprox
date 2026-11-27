# AUDITED-2026-11-27 (orkoprox-ovh-eol-vision-x-migration-1121): Tiefen-Audit, Datei vollstaendig gelesen.
"""Deterministischer Generator fuer SYNTHETISCHE Vision-Testfaelle (OVH-EOL-Migration).

Erzeugt Testbilder samt Soll-Werten fuer vier Klassen:

* ``beleg_dicht``  - dichte A4-Rechnung mit 28-38 Positionen (Extraktion, kleine Schrift)
* ``handschrift``  - simulierte Handschrift (Script-Font + Jitter), NICHT echte Handschrift
* ``multipage``    - dreiseitiger Vertrag (Werte ueber mehrere Bilder verteilt)
* ``zaehlen``      - goods_photo-Simulation: Kartons auf Holzgrund zaehlen

Alle Daten sind erfunden (Namen, IBANs, Nummern); es gibt keine echten Personen- oder
Firmendaten. Jeder Fall nutzt ``random.Random(seed + Klassenindex * 1000 + Fallnummer)``,
alle Pixel-Zufallsquellen laufen ueber diesen Generator. Bei gleichem Seed und gleicher
Pillow-Version sind die PNGs daher byte-identisch.

Pillow wird erst in den Funktionen importiert, das Modul bleibt ohne Pillow importierbar.
Aufruf (mit dem System-``python3``, Pillow ist nicht im .venv)::

    python3 scripts/ovh_eval_set.py --out /pfad/zum/ausgabeverzeichnis --seed 1121 --n 10
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import subprocess
from functools import lru_cache
from pathlib import Path

KLASSEN = ("beleg_dicht", "handschrift", "multipage", "zaehlen")

_FONT_FALLBACKS = {
    "Liberation Sans": ["/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"],
    "Liberation Sans:bold": ["/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"],
    "Liberation Serif": ["/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf"],
    "Liberation Serif:bold": ["/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf"],
    "DejaVu Serif": ["/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"],
    "DejaVu Serif:bold": ["/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"],
    "Z003": ["/usr/share/fonts/opentype/urw-base35/Z003-MediumItalic.otf"],
}
_DEJAVU_SANS = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

VORNAMEN = [
    "Anna", "Bernd", "Christa", "Dieter", "Elke", "Frank", "Gisela", "Hans", "Ines", "Jürgen",
    "Karin", "Lars", "Monika", "Norbert", "Petra", "Rainer", "Sabine", "Thomas", "Ulrike", "Volker",
]
NACHNAMEN = [
    "Brandt", "Köhler", "Wiese", "Hartmann", "Lindner", "Schäfer", "Vogel", "Ackermann", "Berger",
    "Fuchs", "Gärtner", "Heller", "Jäger", "Kruse", "Lange", "Müller", "Neumann", "Pohl", "Sommer",
]
BRANCHEN = [
    "Haustechnik", "Bürobedarf", "Elektrogroßhandel", "Werkzeughandel", "Verpackungen",
    "Baustoffe", "Gartenbedarf", "Maschinenbau", "Metallwaren", "Sanitärtechnik",
]
STRASSEN = ["Lindenstraße", "Gartenweg", "Am Mühlberg", "Bahnhofstraße", "Industrieallee", "Ringstraße"]
ORTE = [
    ("04109", "Leipzig"), ("30159", "Hannover"), ("50667", "Köln"), ("80331", "München"),
    ("01067", "Dresden"), ("70173", "Stuttgart"), ("20095", "Hamburg"), ("99084", "Erfurt"),
]
ARTIKEL = [
    "Sechskantschraube M8x40", "Mutter M8 verzinkt", "Unterlegscheibe 8,4 mm", "Dübel 6x30",
    "Holzschraube 4x50", "Kabelbinder 200 mm", "Klebeband transparent", "Schutzhandschuhe Gr. L",
    "Maschinenöl 1-l-Flasche", "Verlängerungskabel 5 m", "Steckdosenleiste 6-fach",
    "LED-Leuchtmittel E27", "Winkelverbinder 90 mm", "Gewebeband 50 mm", "Schleifpapier K120",
    "Bohrer HSS 6 mm", "Trennscheibe 125 mm", "Rohrschelle 22 mm", "Dichtband 10 m",
    "Aktenordner A4 breit", "Kopierpapier 80 g/m²", "Haftnotizen 76x76", "Versandkarton 400x300",
    "Luftpolsterfolie 50 cm", "Stretchfolie 500 mm", "Palettenband 19 mm", "Etikettenrolle 100x50",
]
ZWECKE = ["Reparatur", "Beratung", "Lieferung", "Wartung", "Anzahlung", "Montage", "Gutschrift"]

_PROMPT_BELEG = (
    "Du siehst das Bild einer Rechnung. Extrahiere daraus die folgenden Angaben und gib "
    "ausschließlich ein JSON-Objekt mit genau diesen Schlüsseln zurück, alle Werte als String: "
    "rechnungsnummer, datum, ust_id, iban, netto, brutto, anzahl_positionen. "
    "datum ist das Rechnungsdatum im Format TT.MM.JJJJ, ust_id die USt-IdNr. des Rechnungsstellers, "
    "iban ohne Leerzeichen, netto und brutto in der Schreibweise des Belegs (z. B. 1.234,56) ohne "
    "Währung, anzahl_positionen die Anzahl der Tabellenpositionen. Kein weiterer Text."
)
_PROMPT_HAND = (
    "Du siehst das Foto einer handschriftlichen Notiz. Gib ausschließlich ein JSON-Objekt mit "
    "genau den Schlüsseln kunde, datum, betrag, telefon, zweck zurück, alle Werte als String "
    "exakt so, wie sie auf der Notiz stehen (datum als TT.MM.JJJJ, betrag mit Währung). "
    "Kein weiterer Text."
)
_PROMPT_MULTI = (
    "Du siehst die drei Seiten eines Vertrags (Seite 1 bis 3). Gib ausschließlich ein "
    "JSON-Objekt mit genau den Schlüsseln vertragsnummer, partei_a, partei_b, laufzeit_monate, "
    "kuendigungsfrist_wochen, monatspreis, gesamtsumme, datum, ort zurück, alle Werte als String. "
    "partei_a ist der Auftraggeber, partei_b der Auftragnehmer (nur der Firmenname), "
    "laufzeit_monate und kuendigungsfrist_wochen nur als Zahl, monatspreis und gesamtsumme in "
    "der Schreibweise des Vertrags (z. B. 1.234,00) ohne Währung, datum ist das "
    "Unterzeichnungsdatum (TT.MM.JJJJ), ort der Unterzeichnungsort. Kein weiterer Text."
)
_PROMPT_ZAEHLEN = (
    'Wie viele Kartons sind auf dem Bild zu sehen? Antworte nur mit einem JSON-Objekt '
    '{"anzahl": <ganze Zahl>}.'
)


# --------------------------------------------------------------------------- Hilfsfunktionen


@lru_cache(maxsize=None)
def _font_pfad(familie: str) -> str:
    """Ermittelt den Font-Pfad per fc-match, mit festen Fallback-Pfaden und DejaVu Sans."""
    try:
        res = subprocess.run(
            ["fc-match", "-f", "%{file}", familie],
            capture_output=True, text=True, timeout=10, check=False,
        )
        pfad = res.stdout.strip()
        if res.returncode == 0 and pfad and Path(pfad).is_file():
            return pfad
    except (OSError, subprocess.SubprocessError):
        pass
    for pfad in _FONT_FALLBACKS.get(familie, []) + [_DEJAVU_SANS]:
        if Path(pfad).is_file():
            return pfad
    raise RuntimeError(f"keine Schrift fuer {familie!r} gefunden")


def _font(familie: str, groesse: int):
    from PIL import ImageFont

    return ImageFont.truetype(_font_pfad(familie), groesse)


def _de(cent: int) -> str:
    """Cent-Betrag im deutschen Zahlenformat: 123456 -> '1.234,56'."""
    euro, rest = divmod(cent, 100)
    return f"{euro:,}".replace(",", ".") + f",{rest:02d}"


def _ziffern(rng: random.Random, n: int) -> str:
    return "".join(str(rng.randint(0, 9)) for _ in range(n))


def _datum(rng: random.Random, monat_von: int = 1, monat_bis: int = 12) -> str:
    return f"{rng.randint(1, 28):02d}.{rng.randint(monat_von, monat_bis):02d}.2026"


def _firma(rng: random.Random) -> str:
    return f"{rng.choice(NACHNAMEN)} {rng.choice(BRANCHEN)} GmbH"


def _rauschen(img, rng: random.Random, amp: int):
    """Addiert gleichverteiltes Luminanzrauschen (0..amp) mit Offset -amp/2, deterministisch."""
    from PIL import Image, ImageChops

    w, h = img.size
    n = Image.frombytes("L", (w, h), rng.randbytes(w * h))
    n = n.point([v * amp // 256 for v in range(256)])
    return ImageChops.add(img, Image.merge("RGB", (n, n, n)), 1.0, -(amp // 2))


def _speichere(img, pfad: Path) -> str:
    img.save(pfad, format="PNG", compress_level=6)
    return hashlib.sha256(pfad.read_bytes()).hexdigest()


def _fall(fid: str, klasse: str, bilder, hashes, prompt, erwartet, bemerkung) -> dict:
    return {
        "id": fid,
        "klasse": klasse,
        "bilder": list(bilder),
        "prompt": prompt,
        "erwartet": erwartet,
        "bild_sha256": list(hashes),
        "bemerkung": bemerkung,
    }


# --------------------------------------------------------------------------- Klasse 1: Beleg


def _beleg(rng: random.Random, out_dir: Path, fid: str) -> dict:
    from PIL import Image, ImageDraw

    breite, hoehe = 1240, 1754
    gr = rng.randint(17, 20)
    f = _font("Liberation Sans", gr)
    fb = _font("Liberation Sans:bold", gr)
    f_titel = _font("Liberation Sans:bold", gr + 14)
    f_firma = _font("Liberation Sans:bold", gr + 6)
    zeile = gr + 8

    img = Image.new("RGB", (breite, hoehe), "white")
    d = ImageDraw.Draw(img)

    firma = _firma(rng)
    plz, ort = rng.choice(ORTE)
    strasse = f"{rng.choice(STRASSEN)} {rng.randint(1, 120)}"
    domain = re.sub(r"[^a-z]", "", firma.lower().replace("ö", "o").replace("ü", "u")
                    .replace("ä", "a").replace("ß", "ss"))
    re_nr = f"RE-2026-{_ziffern(rng, 5)}"
    datum = _datum(rng)
    liefer = _datum(rng, 1, 12)
    kdnr = f"K-{_ziffern(rng, 6)}"
    ust_id = f"DE{_ziffern(rng, 9)}"
    iban = f"DE{_ziffern(rng, 20)}"
    iban_fmt = " ".join(iban[i:i + 4] for i in range(0, len(iban), 4))

    # Kopf links: Lieferant
    d.text((70, 70), firma, font=f_firma, fill="black")
    y = 70 + gr + 18
    for t in (strasse, f"{plz} {ort}", f"Tel. 0{rng.randint(200, 899)} {_ziffern(rng, 7)}",
              f"E-Mail: info@{domain[:18]}.example", f"www.{domain[:18]}.example"):
        d.text((70, y), t, font=f, fill=(40, 40, 40))
        y += zeile

    # Kopf rechts: Belegdaten
    d.text((1170, 66), "RECHNUNG", font=f_titel, fill="black", anchor="ra")
    y = 66 + gr + 30
    for label, wert, fett in (
        ("Rechnungs-Nr.:", re_nr, True), ("Rechnungsdatum:", datum, True),
        ("Lieferdatum:", liefer, False), ("Kundennummer:", kdnr, False),
        ("USt-IdNr.:", ust_id, False), ("Zahlungsziel:", "14 Tage netto", False),
    ):
        d.text((740, y), label, font=f, fill=(60, 60, 60))
        d.text((1170, y), wert, font=fb if fett else f, fill="black", anchor="ra")
        y += zeile

    # Empfaenger
    d.text((70, 255), f"{firma} · {strasse} · {plz} {ort}", font=_font("Liberation Sans", gr - 4),
           fill=(90, 90, 90))
    kplz, kort = rng.choice(ORTE)
    y = 255 + gr + 8
    for t in (f"{rng.choice(NACHNAMEN)} {rng.choice(BRANCHEN)} KG",
              f"z. Hd. {rng.choice(VORNAMEN)} {rng.choice(NACHNAMEN)}",
              f"{rng.choice(STRASSEN)} {rng.randint(1, 99)}", f"{kplz} {kort}"):
        d.text((70, y), t, font=f, fill="black")
        y += zeile

    # Tabelle
    n_pos = rng.randint(28, 38)
    x_pos, x_bez, x_menge, x_ep, x_gs = 70, 130, 790, 990, 1170
    y0 = 420
    zh = 27
    d.rectangle([x_pos - 4, y0, x_gs + 4, y0 + zh + 3], fill=(225, 225, 225))
    for x, t, anker in ((x_pos, "Pos", "la"), (x_bez, "Bezeichnung", "la"), (x_menge, "Menge", "ra"),
                        (x_ep, "Einzelpreis", "ra"), (x_gs, "Gesamt", "ra")):
        d.text((x, y0 + 3), t, font=fb, fill="black", anchor=anker)
    y = y0 + zh + 3
    netto = 0
    for pos in range(1, n_pos + 1):
        if pos % 2 == 0:
            d.rectangle([x_pos - 4, y, x_gs + 4, y + zh - 1], fill=(245, 245, 245))
        bez = f"{rng.choice(ARTIKEL)}, Art.-Nr. {rng.randint(10000, 99999)}"
        while f.getlength(bez) > x_menge - x_bez - 70:
            bez = bez.rsplit(" ", 1)[0]
        menge = rng.randint(1, 60)
        ep = rng.randint(45, 24999)
        gs = menge * ep
        netto += gs
        ty = y + 3
        d.text((x_pos, ty), f"{pos}", font=f, fill="black")
        d.text((x_bez, ty), bez, font=f, fill="black")
        d.text((x_menge, ty), f"{menge}", font=f, fill="black", anchor="ra")
        d.text((x_ep, ty), _de(ep), font=f, fill="black", anchor="ra")
        d.text((x_gs, ty), _de(gs), font=f, fill="black", anchor="ra")
        y += zh
    d.line([x_pos - 4, y, x_gs + 4, y], fill="black", width=2)

    # Summen (kaufmaennisch auf Cent gerundet)
    ust = (netto * 19 + 50) // 100
    brutto = netto + ust
    y += 14
    for label, wert, fett in (("Nettosumme", netto, False), ("zzgl. 19 % USt", ust, False),
                              ("Rechnungsbetrag (brutto)", brutto, True)):
        ff = fb if fett else f
        d.text((740, y), label, font=ff, fill="black")
        d.text((1170, y), f"{_de(wert)} EUR", font=ff, fill="black", anchor="ra")
        y += zeile + 2
    fuss_y = hoehe - 140
    assert y < fuss_y - 10, f"Beleg zu lang: y={y}"

    # Fusszeile
    d.line([70, fuss_y, 1170, fuss_y], fill="black", width=1)
    spalten = (
        (70, ["Bankverbindung", "Fantasiebank Leipzig eG", f"IBAN: {iban_fmt}", "BIC: FANTDE77XXX"]),
        (470, ["Geschäftsführung", f"{rng.choice(VORNAMEN)} {rng.choice(NACHNAMEN)}",
               f"Amtsgericht {ort} HRB {rng.randint(1000, 99999)}", f"Steuernr. {_ziffern(rng, 3)}/{_ziffern(rng, 3)}/{_ziffern(rng, 5)}"]),
        (850, ["Zahlungsbedingungen", "Zahlbar innerhalb 14 Tagen", "ohne Abzug; bei Zahlung in", "7 Tagen 2 % Skonto"]),
    )
    for x, zeilen in spalten:
        yy = fuss_y + 12
        for i, t in enumerate(zeilen):
            d.text((x, yy), t, font=fb if i == 0 else f, fill=(30, 30, 30))
            yy += gr + 6
        assert yy < hoehe - 15

    pfad = out_dir / f"{fid}.png"
    sha = _speichere(img, pfad)
    erwartet = {
        "rechnungsnummer": re_nr, "datum": datum, "ust_id": ust_id, "iban": iban,
        "netto": _de(netto), "brutto": _de(brutto), "anzahl_positionen": str(n_pos),
    }
    return _fall(fid, "beleg_dicht", [pfad.name], [sha], _PROMPT_BELEG, erwartet,
                 f"A4-Rechnung 1240x1754, sehr dicht ({gr}-px-Schrift, {n_pos} Positionen), "
                 "Ablenker: Lieferdatum, Kundennummer, Zahlungsziel; synthetisch/erfunden.")


# --------------------------------------------------------------------------- Klasse 2: Handschrift


def _handschrift(rng: random.Random, out_dir: Path, fid: str) -> dict:
    from PIL import Image, ImageDraw, ImageFilter

    breite, hoehe = 1000, 700
    papier = Image.new("RGB", (breite, hoehe), (255, 250, 205))
    d = ImageDraw.Draw(papier)
    for ly in range(110, hoehe, 80):
        d.line([0, ly, breite, ly], fill=(150, 180, 225), width=2)
    d.line([88, 0, 88, hoehe], fill=(225, 150, 150), width=2)

    kunde = f"{rng.choice(VORNAMEN)} {rng.choice(NACHNAMEN)}"
    datum = _datum(rng)
    betrag = f"{_de(rng.randint(2000, 99999))} EUR"
    telefon = f"0{rng.choice(['151', '160', '171', '172', '176'])} {_ziffern(rng, 7)}"
    zweck = rng.choice(ZWECKE)
    zeilen = [f"Kunde: {kunde}", f"Datum: {datum}", f"Betrag: {betrag}", f"Tel: {telefon}",
              f"Zweck: {zweck}"]

    basis = 46
    font_pfad = _font_pfad("Z003")
    from PIL import ImageFont

    for zi, text in enumerate(zeilen):
        x = 110.0
        y_basis = 190 + zi * 80 - 6  # Grundlinie knapp ueber der Papierlinie
        for ch in text:
            groesse = max(10, round(basis * rng.uniform(0.92, 1.08)))
            fnt = ImageFont.truetype(font_pfad, groesse)
            adv = fnt.getlength(ch) * rng.uniform(0.95, 1.05)
            if ch != " ":
                lw, lh = int(groesse * 1.8), int(groesse * 1.8)
                ax, ay = int(groesse * 0.45), int(groesse * 1.2)
                maske = Image.new("L", (lw, lh), 0)
                ImageDraw.Draw(maske).text((ax, ay), ch, font=fnt, fill=255, anchor="ls")
                maske = maske.rotate(rng.uniform(-4, 4), resample=Image.BICUBIC, center=(ax, ay))
                px = round(x + rng.uniform(-3, 3)) - ax
                py = round(y_basis + rng.uniform(-3, 3)) - ay
                papier.paste((20, 30, 110), (px, py), maske)
            x += adv
        assert x < breite - 20, f"Handschrift-Zeile zu breit: {text!r}"

    papier = _rauschen(papier, rng, 14).filter(ImageFilter.GaussianBlur(0.6))
    pfad = out_dir / f"{fid}.png"
    sha = _speichere(papier, pfad)
    erwartet = {"kunde": kunde, "datum": datum, "betrag": betrag, "telefon": telefon,
                "zweck": zweck}
    return _fall(fid, "handschrift", [pfad.name], [sha], _PROMPT_HAND, erwartet,
                 "simulierte Handschrift (Script-Font + Jitter), NICHT echte Handschrift; "
                 "1000x700, liniertes Papier, Rauschen + leichter Blur.")


# --------------------------------------------------------------------------- Klasse 3: Multipage

# Fuellabsaetze: Zahlen nur aus {2, 3, 5, 7, 10, 12, 14, 15, 21, 30, 40,00, 45, 90}, damit keine
# Zielwerte (Laufzeit 18/24/36/48, Frist 4/6/8, Preise, Summen) kollidieren.
_FUELL = [
    ("Gegenstand", "Der Auftragnehmer erbringt für den Auftraggeber Beratungs- und Betreuungsleistungen "
     "nach Maßgabe der jeweils gültigen Leistungsbeschreibung. Änderungen des Leistungsumfangs "
     "bedürfen der Textform und werden nur wirksam, wenn beide Parteien ihnen zustimmen."),
    ("Mitwirkungspflichten", "Der Auftraggeber stellt rechtzeitig alle für die Leistungserbringung "
     "erforderlichen Unterlagen, Zugänge und Auskünfte zur Verfügung. Verzögerungen, die auf "
     "fehlender Mitwirkung beruhen, verlängern vereinbarte Fristen um mindestens 5 Werktage."),
    ("Zahlungsbedingungen", "Rechnungen sind innerhalb von 14 Tagen nach Zugang ohne Abzug zahlbar. "
     "Bei Zahlungsverzug werden Verzugszinsen in gesetzlicher Höhe berechnet; zusätzlich schuldet "
     "der Schuldner eine Pauschale von 40,00 EUR."),
    ("Vertraulichkeit", "Beide Parteien verpflichten sich, alle im Rahmen dieses Vertrags bekannt "
     "gewordenen vertraulichen Informationen geheim zu halten. Diese Pflicht besteht für einen "
     "Zeitraum von 5 Jahren über das Vertragsende hinaus fort."),
    ("Haftung", "Die Haftung ist bei leichter Fahrlässigkeit auf den vorhersehbaren, "
     "vertragstypischen Schaden begrenzt. Die Haftung für Schäden aus der Verletzung des Lebens, "
     "des Körpers oder der Gesundheit bleibt unberührt."),
    ("Datenschutz", "Soweit personenbezogene Daten verarbeitet werden, halten die Parteien die "
     "einschlägigen datenschutzrechtlichen Vorschriften ein. Eine gesonderte Vereinbarung zur "
     "Auftragsverarbeitung wird bei Bedarf innerhalb von 30 Tagen geschlossen."),
    ("Mängelanzeige", "Erkennbare Mängel sind innerhalb von 10 Tagen nach Entdeckung in Textform "
     "anzuzeigen. Der Auftragnehmer beseitigt berechtigte Mängel nach seiner Wahl durch "
     "Nachbesserung oder erneute Leistungserbringung."),
    ("Höhere Gewalt", "Ereignisse höherer Gewalt, etwa Naturkatastrophen, behördliche Anordnungen "
     "oder großflächige Ausfälle der öffentlichen Infrastruktur, befreien die betroffene Partei "
     "für die Dauer der Störung von ihren Leistungspflichten."),
    ("Unterauftragnehmer", "Der Auftragnehmer darf Dritte als Erfüllungsgehilfen einsetzen, "
     "bleibt dem Auftraggeber gegenüber aber für deren Leistungen verantwortlich. Der Einsatz "
     "neuer Dritter ist mit einem Vorlauf von 21 Tagen anzukündigen."),
    ("Abnahme", "Leistungen gelten als abgenommen, wenn der Auftraggeber nicht binnen 15 Tagen "
     "nach Bereitstellung begründete Einwendungen erhebt. Die Abnahme darf nicht aus "
     "unwesentlichen Gründen verweigert werden."),
    ("Rangfolge", "Bei Widersprüchen gehen die Regelungen dieses Vertrags den Allgemeinen "
     "Geschäftsbedingungen der Parteien vor. Ergänzend gilt das Recht der Bundesrepublik "
     "Deutschland unter Ausschluss des UN-Kaufrechts."),
    ("Schriftform", "Nebenabreden bestehen nicht. Änderungen und Ergänzungen dieses Vertrags "
     "bedürfen der Textform; dies gilt auch für die Aufhebung dieses Textformerfordernisses."),
    ("Salvatorische Klausel", "Sollte eine Bestimmung dieses Vertrags unwirksam sein, bleibt die "
     "Wirksamkeit der übrigen Bestimmungen unberührt. Die Parteien ersetzen die unwirksame "
     "Bestimmung durch eine wirksame, die dem wirtschaftlichen Zweck am nächsten kommt."),
    ("Gerichtsstand", "Für alle Streitigkeiten aus diesem Vertrag ist, soweit gesetzlich zulässig, "
     "der Sitz des Auftragnehmers ausschließlicher Gerichtsstand. Vor Klageerhebung bemühen sich "
     "die Parteien um eine gütliche Einigung innerhalb von 14 Tagen."),
    ("Kommunikation", "Mitteilungen im Rahmen dieses Vertrags erfolgen an die jeweils zuletzt "
     "benannten Ansprechpartner. Änderungen der Kontaktdaten sind unverzüglich mitzuteilen; "
     "Rückfragen werden in der Regel binnen 3 Werktagen beantwortet."),
]
_ROEM = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII", "XIV",
         "XV", "XVI", "XVII", "XVIII"]


def _umbrechen(text: str, font, breite: int) -> list[str]:
    zeilen, akt = [], ""
    for wort in text.split():
        probe = f"{akt} {wort}".strip()
        if font.getlength(probe) <= breite or not akt:
            akt = probe
        else:
            zeilen.append(akt)
            akt = wort
    if akt:
        zeilen.append(akt)
    return zeilen


def _seite(blocks, font, font_b, font_t, seite_nr: int, artikel_start: int):
    """Rendert eine Vertragsseite; optionale Fuellabsaetze (Kopf + Text) fallen bei Platzmangel weg.

    Liefert (Bild, naechste Artikelnummer); ``{n}`` in Koepfen wird fortlaufend nummeriert.
    """
    from PIL import Image, ImageDraw

    b, h, rand, lh = 900, 1273, 70, 30
    textbreite = b - 2 * rand
    nutzhoehe = h - 2 * rand - 20

    def layout(bl):
        out, y = [], 0
        for art, text, _opt in bl:
            if art == "titel":
                out.append((art, [text], y))
                y += 54
            elif art == "kopf":
                out.append((art, [text], y))
                y += lh + 4
            elif art == "absatz":
                zl = _umbrechen(text, font, textbreite)
                out.append((art, zl, y))
                y += len(zl) * lh + 14
            elif art == "zeile":
                out.append((art, [text], y))
                y += lh + 6
        return out, y

    bl = list(blocks)
    while layout(bl)[1] > nutzhoehe:
        opt = [i for i, x in enumerate(bl) if x[2]]
        if not opt:
            raise RuntimeError("Vertragsseite laeuft ueber")
        del bl[opt[-2]:opt[-1] + 1]  # Kopf und zugehoeriger Absatz
    out, _ = layout(bl)

    img = Image.new("RGB", (b, h), "white")
    d = ImageDraw.Draw(img)
    nr = artikel_start
    for art, zl, y in out:
        yy = rand + y
        if art == "titel":
            d.text((b // 2, yy), zl[0], font=font_t, fill="black", anchor="ma")
        elif art == "kopf":
            d.text((rand, yy), zl[0].replace("{n}", _ROEM[nr - 1]), font=font_b, fill="black")
            nr += 1
        elif art == "zeile":
            d.text((rand, yy), zl[0], font=font, fill="black")
        else:
            for i, t in enumerate(zl):
                d.text((rand, yy + i * lh), t, font=font, fill="black")
    d.text((b // 2, h - 50), f"Seite {seite_nr} von 3", font=font, fill=(90, 90, 90), anchor="ma")
    return img, nr


def _multipage(rng: random.Random, out_dir: Path, fid: str) -> dict:
    serif = rng.choice(["DejaVu Serif", "Liberation Serif"])
    f = _font(serif, 20)
    fb = _font(f"{serif}:bold", 20)
    ft = _font(f"{serif}:bold", 30)

    vnr = f"VT-{_ziffern(rng, 6)}"
    partei_a = _firma(rng)
    partei_b = _firma(rng)
    while partei_b == partei_a:
        partei_b = _firma(rng)
    laufzeit = rng.choice([18, 24, 36, 48])
    frist = rng.choice([4, 6, 8])
    preis = rng.randint(149, 899) * 100  # volle Euro, Cent
    summe = laufzeit * preis
    datum = _datum(rng, 5, 12)
    ort = rng.choice(ORTE)[1]
    angebot = f"AN-{_ziffern(rng, 4)} vom {_datum(rng, 1, 3)}"

    fuell = rng.sample(_FUELL, 14)
    for _h, t in fuell:  # Selbstpruefung: Fuelltexte enthalten keine Zielwerte
        zahlen = set(re.findall(r"\d+(?:[.,]\d+)*", t))
        assert not zahlen & {str(laufzeit), str(frist), _de(preis), _de(summe)}, t

    def fa(i):
        h, t = fuell[i]
        return ("kopf", f"Artikel {{n}} – {h}", True), ("absatz", t, True)

    def ziel(titel, text):
        return ("kopf", f"Artikel {{n}} – {titel}", False), ("absatz", text, False)

    s1 = [
        ("titel", "DIENSTLEISTUNGSVERTRAG", False),
        ("zeile", f"Vertragsnummer: {vnr}", False),
        ("absatz", "zwischen", False),
        ("absatz", f"{partei_a}, {rng.choice(ORTE)[1]} – nachfolgend „Auftraggeber“ genannt –", False),
        ("absatz", "und", False),
        ("absatz", f"{partei_b}, {rng.choice(ORTE)[1]} – nachfolgend „Auftragnehmer“ genannt –", False),
        ("absatz", f"Bezug: Angebot {angebot}. Die Parteien vereinbaren Folgendes:", False),
        *fa(0), *fa(1), *fa(2), *fa(3), *fa(4),
    ]
    s2 = [
        *fa(5),
        *ziel("Laufzeit und Kündigung",
              f"Der Vertrag beginnt am ersten Tag des Monats, der auf die Unterzeichnung folgt, "
              f"und hat eine Laufzeit von {laufzeit} Monaten. Er kann von jeder Partei mit einer "
              f"Frist von {frist} Wochen zum Ende der Laufzeit in Textform gekündigt werden. "
              f"Erfolgt keine Kündigung, verlängert er sich jeweils um 12 Monate."),
        *fa(6),
        *ziel("Vergütung",
              f"Für die vereinbarten Leistungen zahlt der Auftraggeber einen Monatspreis von "
              f"{_de(preis)} EUR zuzüglich gesetzlicher Umsatzsteuer, fällig jeweils zum "
              f"Monatsersten. Eine einmalige Einrichtungspauschale von 95,00 EUR wird mit der "
              f"ersten Rechnung abgerechnet."),
        *fa(7), *fa(8),
    ]
    s3 = [
        *fa(9),
        *ziel("Gesamtvergütung",
              f"Über die gesamte Laufzeit ergibt sich eine Gesamtsumme von {_de(summe)} EUR "
              f"(netto), ohne die Einrichtungspauschale und ohne gesetzliche Umsatzsteuer."),
        *fa(10), *fa(11), *fa(12), *fa(13),
        ("zeile", f"Unterzeichnet in {ort}, den {datum}.", False),
        ("zeile", "", False),
        ("zeile", f"Auftraggeber: {partei_a}", False),
        ("zeile", f"Auftragnehmer: {partei_b}", False),
    ]

    namen, hashes = [], []
    artikel = 1
    for nr, bl in enumerate((s1, s2, s3), start=1):
        img, artikel = _seite(bl, f, fb, ft, nr, artikel)
        pfad = out_dir / f"{fid}_p{nr}.png"
        hashes.append(_speichere(img, pfad))
        namen.append(pfad.name)
    erwartet = {
        "vertragsnummer": vnr, "partei_a": partei_a, "partei_b": partei_b,
        "laufzeit_monate": str(laufzeit), "kuendigungsfrist_wochen": str(frist),
        "monatspreis": _de(preis), "gesamtsumme": _de(summe), "datum": datum, "ort": ort,
    }
    return _fall(fid, "multipage", namen, hashes, _PROMPT_MULTI, erwartet,
                 f"3-Seiten-Vertrag 900x1273 ({serif} 20 px), Werte auf Seiten 1-3 verteilt; "
                 "Ablenker: Angebotsdatum, Verlaengerung 12 Monate, Einrichtungspauschale, "
                 "Fristen/Fuellzahlen.")


# --------------------------------------------------------------------------- Klasse 4: Zaehlen


def _kartons(rng: random.Random, groesse: tuple[int, int], n: int, skala: float):
    """Zeichnet n nicht ueberlappende Kartons auf Holzgrund; liefert das Bild."""
    from PIL import Image, ImageChops, ImageDraw, ImageFilter

    b, h = groesse
    sk = max(1, round(skala))  # Zeilenbreiten gerundet

    # Holzgrund: Maserung per Random-Walk je Zeile, Dielenfugen, Rauschen
    holz = Image.new("RGB", (b, h))
    dh = ImageDraw.Draw(holz)
    schatten = 0.0
    for y in range(h):
        schatten = max(-14.0, min(14.0, schatten + rng.uniform(-2.0, 2.0)))
        dh.line([0, y, b, y], fill=(round(200 + schatten), round(158 + schatten), round(105 + schatten)))
    diele = max(20, round(125 * skala))
    for y in range(diele, h, diele):
        dh.line([0, y, b, y], fill=(120, 88, 52), width=sk)
    holz = _rauschen(holz, rng, 18)

    rand = max(6, round(18 * skala))
    luecke = max(3, round(13 * skala)) | 1
    # Planung: Groesse/Winkel ziehen und per Maskentest platzieren (Neustart bei Sackgasse)
    for _versuch in range(30):
        occ = Image.new("L", (b, h), 0)
        plan = []
        ok = True
        for _ in range(n):
            platziert = False
            for _t in range(800):
                w = round(rng.randint(70, 110) * skala)
                hh = round(rng.randint(70, 110) * skala)
                winkel = rng.uniform(-12, 12)
                m = Image.new("L", (w, hh), 255).rotate(winkel, expand=True, resample=Image.BICUBIC)
                m = m.point([255 if v > 40 else 0 for v in range(256)])
                mw, mh = m.size
                if mw + 2 * rand >= b or mh + 2 * rand >= h:
                    continue
                x = rng.randint(rand, b - rand - mw)
                y = rng.randint(rand, h - rand - mh)
                md = m.filter(ImageFilter.MaxFilter(luecke))
                reg = occ.crop((x, y, x + mw, y + mh))
                if ImageChops.multiply(reg, md).getbbox() is None:
                    occ.paste(255, (x, y), m)
                    plan.append((w, hh, winkel, x, y, m))
                    platziert = True
                    break
            if not platziert:
                ok = False
                break
        if ok:
            break
    else:
        raise RuntimeError("Karton-Platzierung gescheitert")

    # Schatten zuerst (alle), danach Kartons
    off = max(2, round(7 * skala))
    for _w, _hh, _wi, x, y, m in plan:
        s = m.filter(ImageFilter.GaussianBlur(max(1.0, 4 * skala))).point([v * 40 // 100 for v in range(256)])
        holz.paste((0, 0, 0), (x + off, y + off), s)

    for w, hh, winkel, x, y, m in plan:
        r, g, bl = (rng.randint(-10, 10) for _ in range(3))
        tile = Image.new("RGB", (w, hh))
        dt = ImageDraw.Draw(tile)
        for ty in range(hh):  # Verlauf: oben heller
            k = round(20 * (1 - ty / hh))
            dt.line([0, ty, w, ty], fill=(158 + r + k, 110 + g + k, 62 + bl + k))
        dt.rectangle([w - max(2, round(6 * skala)), 0, w, hh], fill=(135 + r, 92 + g, 50 + bl))
        # Klappennaht und Klebeband entlang der Mitte
        tb = max(6, round(16 * skala))
        cx = w // 2
        dt.line([cx, 0, cx, hh], fill=(110, 74, 38), width=sk)
        dt.rectangle([cx - tb // 2, 0, cx + tb // 2, hh], fill=(226, 204, 154), outline=(176, 150, 100))
        dt.rectangle([0, 0, w - 1, hh - 1], outline=(92, 60, 30), width=max(2, round(3 * skala)))
        tile = tile.rotate(winkel, expand=True, resample=Image.BICUBIC)
        holz.paste(tile, (x, y), m)
    return holz


def _zaehlen(rng: random.Random, out_dir: Path, fid: str) -> dict:
    n = rng.randint(4, 30)
    img = _kartons(rng, (1000, 750), n, 1.0)
    pfad = out_dir / f"{fid}.png"
    sha = _speichere(img, pfad)
    return _fall(fid, "zaehlen", [pfad.name], [sha], _PROMPT_ZAEHLEN, {"anzahl": str(n)},
                 f"goods_photo-Simulation: synthetisches Draufsichtbild 1000x750, {n} Kartons "
                 "auf Holzgrund, nicht ueberlappend, leicht rotiert.")


# --------------------------------------------------------------------------- Oeffentliche API

_GENERATOREN = (_beleg, _handschrift, _multipage, _zaehlen)


def build_vision_set(out_dir: Path, seed: int = 1121, n_per_class: int = 10) -> list[dict]:
    """Schreibt die PNGs nach ``out_dir`` und liefert je Fall ein Manifest-Dict."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    faelle: list[dict] = []
    for ki, (klasse, gen) in enumerate(zip(KLASSEN, _GENERATOREN, strict=True)):
        for i in range(1, n_per_class + 1):
            rng = random.Random(seed + ki * 1000 + i)
            faelle.append(gen(rng, out_dir, f"{klasse}_{i:02d}"))
    return faelle


def kleinbild_probe(out_dir: Path) -> dict:
    """Kleiner Fall der Klasse ``zaehlen``: genau 3 Kartons auf 500x375 px (Faehigkeits-Probe)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(1121 + 9000)
    img = _kartons(rng, (500, 375), 3, 0.5)
    pfad = out_dir / "kleinbild_probe.png"
    sha = _speichere(img, pfad)
    return _fall("kleinbild_probe", "zaehlen", [pfad.name], [sha], _PROMPT_ZAEHLEN,
                 {"anzahl": "3"},
                 "Vision-Faehigkeitsprobe: 500x375 px, genau 3 Kartons, synthetisch.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True, type=Path, help="Ausgabeverzeichnis")
    ap.add_argument("--seed", type=int, default=1121)
    ap.add_argument("--n", type=int, default=10, help="Faelle je Klasse")
    args = ap.parse_args()
    faelle = build_vision_set(args.out, seed=args.seed, n_per_class=args.n)
    (args.out / "manifest.json").write_text(
        json.dumps(faelle, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"{len(faelle)} Faelle nach {args.out} geschrieben (manifest.json)")


if __name__ == "__main__":
    main()
