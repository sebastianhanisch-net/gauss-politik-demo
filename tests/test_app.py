"""AppTest: Start, jedes Preset, Permalink, jeder Regler an seinen Grenzen, PDF erst auf Klick."""

import os
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import gap_constants as C
import gap_presets as P

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))


def _fresh_app() -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _regler(at, key):
    for art in ("select_slider", "selectbox", "number_input"):
        try:
            return getattr(at.sidebar, art)(key=key)
        except KeyError:
            continue
    raise AssertionError(key)


def test_app_loads_with_standard_values():
    at = _fresh_app()
    assert at.title[0].value == "🎲 Die Zahl direkt lernen"
    assert [s.value for s in at.subheader] == ["🧩 Vom Wurf zur Richtung", "🔬 Wie laut ist die Richtung?", "🔬 Fester oder normierter Schritt?",
                                               "🔬 Stellgrenze: welche Aktion gehört in den Score?", "🔬 Wann ist σ egal?",
                                               "🚧 Wo die Annahmen enden"]
    assert len(at.metric) == 3


def test_fach_begriffe_werden_oben_erklaert():
    at = _fresh_app()
    text = next(e for e in at.expander if e.label == "So funktioniert Die Zahl direkt lernen")
    inhalt = " ".join(m.value for m in text.markdown)
    for wort in ("Stetige Aktion", "Regel und Gewicht", "J/J\\*", "instabil"):
        assert wort in inhalt


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_jedes_preset(name):
    at = _fresh_app()
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert not at.exception, [str(e) for e in at.exception]


def test_alle_regler_zugleich_auf_maximum_und_minimum():
    for rand in ("lo", "hi"):
        at = _fresh_app()
        for key, spec in P.SETTING_SPECS.items():
            _regler(at, key).set_value(spec.lo if rand == "lo" else spec.hi)
        at.run()
        assert not at.exception, (rand, [str(e) for e in at.exception])


def test_neuer_zufalls_seed():
    at = _fresh_app()
    next(b for b in at.sidebar.button if b.label.startswith("🎲")).click().run()
    assert not at.exception
    assert 0 <= _regler(at, "seed_input").value <= C.SEED_MAX


def test_permalink_stellt_die_einstellung_her():
    at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT)
    for k, v in {"s1": "1.0", "b": "ohne", "e": "10", "st": "null", "f": "3.0", "s2": "0.1", "um": "1.0", "s3": "1.0", "k": "1.2",
                 "s": "0.05", "b4": "zeit", "seed": "7"}.items():
        at.query_params[k] = v
    at.run()
    assert not at.exception
    erwartet = {"sigma1_wahl": 1.0, "basis_wahl": "ohne", "episoden_wahl": 10, "start_wahl": "null", "faktor_wahl": 3.0, "sigma2_wahl": 0.1,
                "um_wahl": 1.0, "sigma3_wahl": 1.0, "k3_wahl": 1.2, "stoer_wahl": 0.05, "basis4_wahl": "zeit", "seed_input": 7}
    for key, wert in erwartet.items():
        assert _regler(at, key).value == wert, key


def test_permalink_mit_unsinn_stuerzt_nicht():
    at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT)
    at.query_params["s1"] = "abc"
    at.query_params["f"] = "nan"
    at.query_params["seed"] = "-5"
    at.run()
    assert not at.exception
    assert _regler(at, "sigma1_wahl").value == C.DEFAULT_SIGMA
    assert _regler(at, "seed_input").value == 0


def test_pdf_erst_auf_klick():
    at = _fresh_app()
    assert not at.get("download_button")
    at.button(key="pdf_knopf").click().run()
    assert not at.exception
    assert len(at.get("download_button")) == 1
    _regler(at, "faktor_wahl").set_value(10.0).run()
    assert not at.get("download_button")


def test_pdf_bericht_ist_ein_pdf():
    from gap_pdf_export import bericht, latin1
    daten = bericht("Die Zahl direkt lernen", [("J/J*", "1,004"), ("σ", "0,3")], ["**Fett:** σ → α, ≤ 2, „Zitat“ und |g*|"])
    assert daten.startswith(b"%PDF") and len(daten) > 800
    assert latin1("σ → α ≤ −1") == "sigma -> alpha <= -1"
