"""Verdikte an von Hand gesetzten Werten: jede Schwelle und jede Zahl im Text."""

import pytest

import gap_evaluation as ev

INF = float("inf")


def test_zahlen_als_text():
    assert ev.komma(1.25, 1) == "1,2" and ev.komma(1.0) == "1,00"
    assert ev.ganz(16000) == "16 000" and ev.ganz(1234.4) == "1 234"
    assert ev.prozent(0.256) == "26 %" and ev.prozent(0.0, 1) == "0,0 %"
    assert ev.jj(1.00441) == "1,004" and ev.jj(8358.5) == "8 358" and ev.jj(INF) == "instabil" and ev.jj(None) == "instabil"
    assert ev.num_kurz(0.7) == "0,70" and ev.num_kurz(27.4) == "27,4" and ev.num_kurz(411.4) == "411"


def test_rauschen_warnt_ab_einem_deutlichen_anteil_kippender_schritte():
    art, text = ev.verdict_rauschen(1.6, 0.281, 4)
    assert art == "warning" and "**größer als der Gradient selbst**" in text and "1,60-mal" in text and "**kippt die Regelung in 28,1 %**" in text
    art, text = ev.verdict_rauschen(0.5, 0.02, 100)
    assert art == "info" and "**kleiner als der Gradient selbst**" in text and "nur in 2,0 %" in text
    assert ev.verdict_rauschen(0.5, 0.05, 4)[0] == "info"             # genau an der Schwelle noch nicht warnen
    assert ev.verdict_rauschen(0.5, 0.0, 100)[0] == "success"
    art, text = ev.verdict_rauschen(1.0, 0.0, 100)                     # genau 1 gilt als „größer"
    assert art == "info" and "größer als der Gradient" in text and "Keine der Schätzungen" in text


@pytest.mark.parametrize("args,art,anfang", [
    ((1.01, 0.1, 1.01, 0.1), "warning", "**Beide Schrittarten kippen**"),
    ((1.01, 0.1, 1.01, 0.0), "warning", "**Nur der feste Schritt kippt**"),
    ((1.01, 0.0, 1.01, 0.1), "warning", "**Nur der normierte Schritt kippt**"),
    ((1.004, 0.0, 1.019, 0.0), "success", "**Beide Schrittarten tragen**"),
    ((1.004, 0.0, 1.09, 0.0), "info", "**Keine kippt, aber der normierte Schritt bleibt zurück.**"),
    ((1.09, 0.0, 1.004, 0.0), "info", "**Keine kippt, aber der feste Schritt bleibt zurück.**"),
    ((1.10, 0.0, 1.15, 0.0), "info", "**Keine kippt, und beide bleiben ähnlich weit zurück.**"),
    ((1.001, 0.0, 1.021, 0.0), "info", "**Keine kippt, aber der normierte Schritt bleibt zurück.**"),
])
def test_schrittvergleich_deckt_alle_faelle(args, art, anfang):
    bekommen, text = ev.verdict_schritte(*args)
    assert bekommen == art and text.startswith(anfang)


def test_schrittvergleich_nennt_die_zahlen_und_instabil():
    art, text = ev.verdict_schritte(INF, 0.25, 1.009, 0.0)
    assert art == "warning" and "fest instabil, normiert 1,009" in text and "fest 25 %" in text and "normiert 0 %" in text


@pytest.mark.parametrize("args,art,anfang", [
    ((7.8, 0.25, 1.009, 0.0), "warning", "**Nur beim festen Schritt bleiben Läufe instabil.**"),
    ((1.01, 0.0, 1.3, 0.1), "warning", "**Nur beim normierten Schritt bleiben Läufe instabil.**"),
    ((7.8, 0.25, 1.3, 0.1), "warning", "**Bei beiden Schrittarten bleiben Läufe instabil.**"),
    ((1.004, 0.0, 1.009, 0.0), "success", "**Beide Schrittarten tragen**: am Ende ist kein Lauf instabil"),
    ((1.5, 0.0, 1.009, 0.0), "info", "**Am Ende ist kein Lauf instabil, aber der feste Schritt bleibt zurück.**"),
])
def test_schrittvergleich_bei_instabilem_start_spricht_nicht_von_kippen(args, art, anfang):
    bekommen, text = ev.verdict_schritte(*args, stabiler_start=False)
    assert bekommen == art and text.startswith(anfang) and "am Ende instabil:" in text and "kippt" not in text


def test_grenze_greift_kaum():
    art, text = ev.verdict_grenze(0.027, 0.005, [0.028, 0.006], [0.024, 0.005], [0.006, 0.003], [0.006, 0.003])
    assert art == "success" and "**Die Grenze greift kaum**" in text and "0,5 %" in text and "mit der quadratischen Basislinie" in text


def test_grenze_faelle_je_basislinie():
    assert ev.fall_basis(-0.27, [-0.268, 0.01], [-2.24, 0.075]) == "verschoben"
    assert ev.fall_basis(-0.27, [-0.268, 0.01], [-0.265, 0.01]) == "kaum"
    assert ev.fall_basis(0.30, [0.30, 0.005], [-0.013, 0.027]) == "verloren"
    assert ev.fall_basis(0.30, [0.30, 0.005], [-0.20, 0.027]) == "vorzeichen"
    # die 2-Standardfehler-Regel greift auch bei kleinen Mitteln
    assert ev.fall_basis(0.0, [0.005, 0.01], [0.02, 0.01]) == "kaum"


def test_grenze_verdikt_art_und_text():
    art, text = ev.verdict_grenze(-0.273, 0.3, [-0.268, 0.01], [-2.241, 0.075], [-0.224, 0.003], [-0.141, 0.003])
    assert art == "info" and "30 %" in text and "gewürfelt -0,268, angelegt -2,241" in text and "deutlich anders als die gewürfelte" in text
    art, text = ev.verdict_grenze(0.304, 0.3, [0.300, 0.005], [-0.20, 0.027], [0.26, 0.002], [0.261, 0.002])
    assert art == "warning" and "**das Vorzeichen ist falsch**" in text
    art, _ = ev.verdict_grenze(0.304, 0.3, [0.300, 0.005], [-0.013, 0.027], [0.26, 0.002], [0.261, 0.002])
    assert art == "warning"
    art, text = ev.verdict_grenze(-0.069, 0.2, [-0.068, 0.005], [-0.066, 0.005], [-0.060, 0.003], [-0.059, 0.003])
    assert art == "success" and text.count("kaum Unterschied") == 2


def test_sigma_verdikt_an_der_schwelle():
    art, text = ev.verdict_sigma({0.03: 27.4, 0.3: 1.63, 3.0: 1.41}, "quad")
    assert art == "warning" and text.startswith("**σ zählt**") and "bei σ = 0,03 das 19,4-Fache von dem bei σ = 3,00" in text
    art, text = ev.verdict_sigma({0.03: 0.78, 0.3: 1.28, 1.0: 1.47}, "quad")
    assert art == "info" and text.startswith("**σ zählt wenig**") and "1,9-Fache" in text and "(0,78 bis 1,47)" in text
    assert ev.verdict_sigma({0.03: 3.0, 1.0: 1.0}, "quad")[0] == "warning"      # genau 3 zählt
    assert ev.verdict_sigma({0.03: 2.99, 1.0: 1.0}, "quad")[0] == "info"


def test_kernverdikt_nennt_start_und_anteile():
    art, text = ev.verdict_kern(1.004, 1.007, 1.44, 0.256, 0.458)
    assert art == "info" and "J/J* = 1,004 (fest) und 1,007 (normiert), Start 1,440" in text
    assert "16 000 Schritten" in text and "aus 4 Episoden" in text and "26 % bis 46 %" in text
    assert "quadratischer Basislinie aus demselben Stapel" in text and "σ = 0,1, 0,3 und 1" in text
