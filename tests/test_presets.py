"""Presets: vollständig, gültige Werte, erwartete Verdikt-Zeile je Preset."""

import pytest

import gap_constants as C
import gap_evaluation as ev
import gap_presets as P
import gap_tabelle as T


def werte(name):
    """Alle Regler eines Presets, mit Standardwerten ergänzt."""
    return {k: C.PRESETS[name].get(k, P.SETTING_SPECS[s].default) for k, s in P.PRESET_KEYS.items()}


def test_jedes_preset_hat_einen_hilfetext_und_nur_bekannte_schluessel():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) <= set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_preset_werte_sind_reglerstufen():
    for name, preset in C.PRESETS.items():
        for k, wert in preset.items():
            spec = P.SETTING_SPECS[P.PRESET_KEYS[k]]
            assert wert in spec.optionen if spec.optionen else spec.lo <= wert <= spec.hi, (name, k)


def test_erstes_preset_ist_die_voreinstellung():
    assert C.PRESETS[next(iter(C.PRESETS))] == {}


def test_setting_specs_decken_jeden_preset_schluessel():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)


def _verdikte(name):
    v = werte(name)
    a = ev.analyse_rauschen(v["sigma1"], v["basis"], v["episoden"], v["seed"])
    z_f, z_n = T.e2_zeile(v["start"], v["sigma2"], "fest", v["faktor"]), T.e2_zeile(v["start"], v["sigma2"], "norm", v["faktor"])
    zelle = T.grenze_gradient(v["k3"], v["sigma3"], v["um"])
    rel = T.rauschen(v["stoer"], v["basis4"])
    return (ev.verdict_rauschen(a["rel"], a["kippt"], v["episoden"]),
            ev.verdict_schritte(T.inf(z_f["median"]), z_f["unterwegs"], T.inf(z_n["median"]), z_n["unterwegs"], v["start"] == "nah"),
            ev.verdict_grenze(zelle["exakt"], zelle["geklemmt_anteil"], zelle["quad_fremd|gewuerfelt"], zelle["quad_fremd|angelegt"],
                              zelle["quad|gewuerfelt"], zelle["quad|angelegt"]),
            ev.verdict_sigma(rel, v["basis4"]))


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_jedes_preset_liefert_seine_erwartete_verdikt_zeile(name):
    (a1, t1), (a2, t2), (a3, t3), (a4, t4) = _verdikte(name)
    erwartet = ERWARTET[name]
    assert (a1, a2, a3, a4) == erwartet["arten"], (name, (a1, a2, a3, a4), t1, t2, t3, t4)
    for text, teil in zip((t1, t2, t3, t4), erwartet["teile"]):
        assert teil in text, (name, teil, text)


_STANDARD = {
    "arten": ("warning", "success", "info", "warning"),
    "teile": ("kippt die Regelung in 25,2 %", "**Beide Schrittarten tragen**", "35 % der Aktionen", "**σ zählt**"),
}


def _wie_standard(**ersetzt):
    """Erwartung wie beim Standard, mit den in Argumenten a1..a4 = (Art, Textteil) genannten Abweichungen."""
    arten, teile = list(_STANDARD["arten"]), list(_STANDARD["teile"])
    for schluessel, (art, teil) in ersetzt.items():
        i = int(schluessel[1]) - 1
        arten[i], teile[i] = art, teil
    return {"arten": tuple(arten), "teile": tuple(teile)}


ERWARTET = {
    "Am Wagen (Voreinstellung)": _STANDARD,
    "Ohne Basislinie": _wie_standard(a1=("warning", "kippt die Regelung in 84,6 %"), a4=("warning", "ohne Basislinie ist das relative Rauschen")),
    "Zehnfache Schrittweite": _wie_standard(a2=("warning", "**Nur der feste Schritt kippt**")),
    "Ohne Störung": _wie_standard(a4=("info", "**σ zählt wenig**")),
    "Enge Stellgrenze": _wie_standard(a3=("warning", "**das Vorzeichen ist falsch**")),
    "Start bei K = 0": _wie_standard(a2=("warning", "**Nur beim festen Schritt bleiben Läufe instabil.**")),
}
