"""Randfälle: Permalink-Einrasten, instabile Regeln, leere Ausschnitte, Grenzen der Bibliotheksfunktionen."""

import numpy as np
import pytest

import gap_constants as C
import gap_evaluation as ev
import gap_exakt as ex
import gap_presets as P
import gap_welt as w


def test_permalink_rastet_auf_reglerstufen_ein():
    s = P.SETTING_SPECS
    assert P.begrenze(s["sigma1_wahl"], "0.29") == 0.3
    assert P.begrenze(s["sigma1_wahl"], "1e9") == 3.0 and P.begrenze(s["sigma1_wahl"], "-4") == 0.03
    assert P.begrenze(s["basis_wahl"], "quad") == "quad" and P.begrenze(s["basis_wahl"], "Quad") is None
    assert P.begrenze(s["episoden_wahl"], "50") == 10 and P.begrenze(s["episoden_wahl"], "abc") is None
    assert P.begrenze(s["sigma1_wahl"], "nan") is None
    assert P.begrenze(s["seed_input"], "-3") == 0 and P.begrenze(s["seed_input"], "10000000") == C.SEED_MAX
    assert P.begrenze(s["um_wahl"], "inf") is None and P.begrenze(s["um_wahl"], "1e9") == 2.0


def test_stabilitaet_bei_nicht_endlichen_und_instabilen_regeln():
    st = w.skalar()
    Ks = np.array([[[0.618]], [[0.0]], [[2.0]], [[3.0]], [[np.nan]]])
    aus = ex.kosten_viele(st, Ks)
    assert np.isfinite(aus[0]) and all(np.isinf(aus[1:]))
    assert ex.stabil_viele(st, Ks[:4]).tolist() == [True, False, False, False]
    assert np.isinf(ex.kosten_viele(st, Ks[1:2])).all()


def test_wolke_ohne_kippende_und_nur_kippende_schaetzungen():
    a = ev.analyse_rauschen(0.3, "quad", 100, 1000, n_stapel=20)
    assert a["g"].shape == (20, 2) and a["stabil"].shape == (20,) and 0 <= a["kippt"] <= 1
    assert a["rel"] > 0 and a["alpha"] > 0 and a["g_exakt"].shape == (2,)


def test_wachsendes_beispiel_und_episode():
    wa = ev.beispiel_wachsen(0.3, 1000)
    assert [z["episoden"] for z in wa["zeilen"]] == list(ev.BEISPIEL_EPISODEN) and wa["zeilen"][-1]["schritte"] == 1024 * 20
    assert wa["zeilen"][-1]["fehler"] < wa["zeilen"][0]["fehler"]
    ep = ev.beispiel_episode(0.3, 1000)
    assert ep["mittel"].shape == ep["aktion"].shape == ep["kosten"].shape == (20,)
    assert ep["aktion"] - ep["mittel"] == pytest.approx(0.3 * __import__("gap_rng").normal(1000, 3, 0, np.arange(20)))
