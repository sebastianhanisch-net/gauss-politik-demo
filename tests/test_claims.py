"""Jede Zahl der README gegen die Messreihen (`gap_daten.json`) und Stichproben davon gegen eine Neurechnung.

Die Texte werden aus den Messwerten neu gebaut und in der README gesucht: ändert sich eine Zahl, fällt es hier auf. Neurechnungen laufen über
dieselben Funktionen wie `tools/gap_erzeugen.py` (dort auch `--check` für alles). Toleranzen wegen BLAS-Rundung."""

import re
from pathlib import Path

import numpy as np
import pytest

import gap_constants as C
import gap_evaluation as ev
import gap_hand as H
import gap_messung as M
import gap_tabelle as T
import gap_welt as w

README = (Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8")


def k(x, stellen=2):
    return ev.komma(x, stellen)


def steht(*teile):
    for t in teile:
        assert t in README, f"nicht in der README: {t!r}"


def anteil(x, stellen=0):
    return ev.prozent(x, stellen)


def s4(f0, sig, strecke="wagen", seed="1000"):
    return T.schritt(strecke, f0, sig, 4, seed)


# ------------------------------------------------------------------ der einzelne Schritt

def test_kippen_am_wagen():
    selbst = [s4(0.6, s)["fest"] for s in (0.1, 0.3, 1.0)]
    fremd = [s4(0.6, s, seed="fremd")["fest"] for s in (0.1, 0.3, 1.0)]
    steht(f"{anteil(selbst[0])} bei σ = 0,1, {anteil(selbst[1])} bei σ = 0,3, {anteil(selbst[2])} bei σ = 1",
          f"Nachbarstapel {anteil(fremd[0])}, {anteil(fremd[1])} und {anteil(fremd[2])}")
    assert all(0.25 <= x <= 0.5 for x in selbst)            # „in jedem vierten bis zweiten Fall"
    steht("in jedem\nvierten bis zweiten Fall")


def test_kuerzerer_schritt_und_mehr_daten():
    z = s4(0.6, 0.3)
    assert z["klein"] == 0.0
    steht(f"Mit α/4 kippen {anteil(z['viertel'])}, mit α/10 keiner von 4 000",
          f"Median von J/J* nach dem vollen Schritt ist {k(z['j_nach']['1.0'])} und damit schlechter als der Start ({k(z['start'])})",
          f"Aus 100 Episoden je Schritt kippen {anteil(T.schritt('wagen', 0.6, 0.3, 100)['fest'], 2)}")
    assert all(s4(0.6, s)["j_nach"]["1.0"] > s4(0.6, s)["start"] for s in (0.1, 0.3, 1.0))   # aus 4 Episoden schlechter als der Start


def test_skalar_kippt_seltener():
    v = [s4(0.6, s, "skalar")["fest"] for s in (0.1, 0.3, 1.0)]
    steht(f"{anteil(v[0])} bei σ = 0,1, {anteil(v[1], 1)} bei σ = 0,3, {anteil(v[2], 1)} bei σ = 1")
    selbst = max(s4(f, s, "skalar")["fest"] for f in (0.6, 0.3) for s in (0.3, 1.0))
    fremd = max(s4(f, s, "skalar", "fremd")["fest"] for f in (0.6, 0.3) for s in (0.3, 1.0))
    steht(f"höchstens {anteil(selbst)} mit der Basislinie aus demselben Stapel, bis {anteil(fremd)} mit der aus dem Nachbarstapel")


def test_einzelschritt_neu_gerechnet():
    st = w.wagen()
    neu = M.schritt_messen(st, 0.6 * w.riccati(st)[1], 0.3, 4, 1000, 4000)
    alt = s4(0.6, 0.3)
    for schluessel in ("fest", "viertel", "klein", "norm"):
        assert neu[schluessel] == pytest.approx(alt[schluessel], abs=0.01)
    assert neu["j_nach"]["1.0"] == pytest.approx(alt["j_nach"]["1.0"], rel=0.03)


# ------------------------------------------------------------------ Rauschen und Mittel

def test_rauschen():
    r = {b: T.rauschen(0.2, b)[0.3] for b in C.BASEN}
    steht(f"keine Basislinie {r['ohne']:.0f}, Zeitmittel {k(r['zeit'], 1)}, quadratisch {k(r['quad'], 1)}, exakte Werte {k(r['exakt'], 1)}")
    ohne, mit = T.rauschen(0.0, "quad"), T.rauschen(0.2, "quad")
    steht(f"nur um das {k(max(ohne.values()) / min(ohne.values()), 1)}-Fache",
          f"bei σ = 0,03 das {mit[0.03] / mit[3.0]:.0f}-Fache von dem bei σ = 3")


def test_rauschen_neu_gerechnet():
    st = w.wagen(s=0.2)
    K = M.start_regel(st, "nah")
    g_exakt = M.ex.gradient(st, K, 0.3, C.T)
    X, U, eps, Cc = M._bahnen_bloecke(st, K, 0.3, 4000)
    for basis in ("quad", "zeit"):
        g = M._schaetze_bloecke(st, K, 0.3, X, U, eps, Cc, basis)
        assert M.sc.relatives_rauschen(g, g_exakt) == pytest.approx(T.rauschen(0.2, basis)[0.3], rel=0.03)


def test_mittel_der_schaetzung():
    m = T.abschnitt("mittelwert")
    selbst, fremd = m["wagen|0.3|quad"], m["wagen|0.3|quad_fremd"]
    steht(f"{k(selbst['verhaeltnis'][0])}- bzw. {k(selbst['verhaeltnis'][1])}-mal",
          f"{k(fremd['verhaeltnis'][0])}- bzw. {k(fremd['verhaeltnis'][1])}-mal", "Kosinus über 0,999")
    assert min(selbst["kosinus"], fremd["kosinus"]) > 0.999
    for schluessel, z in m.items():                                    # ohne Stellgrenze bleibt die Richtung in allen Fällen erhalten
        assert z["kosinus"] > 0.999, schluessel


# ------------------------------------------------------------------ Lernläufe

def test_lernen_mit_abgestimmter_schrittweite():
    f, n = T.e2_zeile("nah", 0.3, "fest", 1.0), T.e2_zeile("nah", 0.3, "norm", 1.0)
    steht(f"J/J* = {k(f['start'])}", f"Median {k(f['median'], 3)} fest und {k(n['median'], 3)} normiert")
    assert f["unterwegs"] == 0 and n["unterwegs"] == 0


def test_basislinie_beim_lernen():
    f = {b: T.lernen("wagen", C.BUDGET, "fest", b, 0.3) for b in ("ohne", "zeit", "quad")}
    n = {b: T.lernen("wagen", C.BUDGET, "norm", b, 0.3) for b in ("ohne", "zeit", "quad")}
    steht(f"ohne {k(f['ohne']['median'], 3)} / {k(n['ohne']['median'], 3)}, Zeitmittel {k(f['zeit']['median'], 3)} / {k(n['zeit']['median'], 3)}, "
          f"quadratisch {k(f['quad']['median'], 3)} / {k(n['quad']['median'], 3)}",
          f"bleiben {anteil(f['ohne']['instabil'])} der Läufe instabil")


def test_zehnfach_und_start_null():
    f, n = T.e2_zeile("nah", 0.3, "fest", 10.0), T.e2_zeile("nah", 0.3, "norm", 10.0)
    assert f["instabil"] == 1.0 and n["instabil"] == 0.0
    steht(f"normiert ist am Ende keiner instabil (Median {k(n['median'])})", "fest werden alle 32 Läufe instabil")
    f0, n0 = T.e2_zeile("null", 0.3, "fest", 1.0), T.e2_zeile("null", 0.3, "norm", 1.0)
    assert n0["instabil"] == 0.0
    steht(f"fest bleiben {anteil(f0['instabil'])} der Läufe instabil (Median {k(f0['median'], 1)};",
          f"normiert keiner (Median {k(n0['median'], 3)})")


def test_lernlauf_neu_gerechnet():
    st = w.wagen()
    alt = T.e2_zeile("nah", 0.3, "fest", 1.0)
    neu = M.kurve(st, "nah", "fest", "quad", 0.3, alt["alpha"], C.BUDGET)
    assert neu["median"] == pytest.approx(alt["median"], abs=0.002) and neu["instabil"] == alt["instabil"]


# ------------------------------------------------------------------ Stellgrenze

@pytest.mark.parametrize("um", [0.5, 0.25, 1.0])
def test_stellgrenze_tabelle(um):
    z = T.grenze_gradient(0.618, 0.3, um)

    def zahl(x, vorzeichen=False):
        text = k(abs(x), 3)
        return ("−" if x < 0 else "+" if vorzeichen else "") + text

    zeile = (f"| {zahl(z['exakt'])} | {zahl(z['quad_fremd|gewuerfelt'][0])} / {zahl(z['quad_fremd|angelegt'][0])} | "
             f"{zahl(z['quad|gewuerfelt'][0])} / {zahl(z['quad|angelegt'][0], True)} |")
    steht(zeile, f"{anteil(z['geklemmt_anteil'])}")


def test_stellgrenze_neu_gerechnet():
    neu = M.grenze_zelle(0.618, 0.3, 0.5)
    alt = T.grenze_gradient(0.618, 0.3, 0.5)
    assert neu["exakt"] == pytest.approx(alt["exakt"], rel=0.01)
    for basis in ("quad", "quad_fremd"):
        for art in ("gewuerfelt", "angelegt"):
            assert neu[f"{basis}|{art}"][0] == pytest.approx(alt[f"{basis}|{art}"][0], rel=0.03)


def test_handbeispiel_und_vergleichswerte():
    exakt, _, angelegt = H.lineare_kosten_an_der_grenze()
    steht(f"die Ableitung {k(exakt, 3)}", f"kommt {k(angelegt, 3)} heraus")
    steht(f"Skalar, u_max 0,5: {k(C.J_GRENZE[('skalar', 0.5)], 4)}", f"Wagen, u_max 0,3: {k(C.J_GRENZE[('wagen', 0.3)], 4)}")


def test_lernlaeufe_an_der_grenze_und_die_beste_gewuerfelte_regel():
    g = T.abschnitt("grenze_lernen")
    besser = 0
    for strecke, name, um in (("skalar", "Skalar", "0,5"), ("wagen", "Wagen", "0,3")):
        for schritt, wort in (("fest", "fest"), ("norm", "normiert")):
            for art, art_wort in (("gewuerfelt", "gewürfelt"), ("angelegt", "angelegt")):
                werte = [k(g[f"{strecke}|{schritt}|{art}|{b}"]["median"], 3) for b in (C.BUDGET, C.BUDGET_LANG)]
                steht(f"| {name}, u_max {um} | {wort} | {art_wort} | {werte[0]} | {werte[1]} |")
            besser += sum(g[f"{strecke}|{schritt}|angelegt|{b}"]["median"] < g[f"{strecke}|{schritt}|gewuerfelt|{b}"]["median"]
                          for b in (C.BUDGET, C.BUDGET_LANG))
    steht(f"In {besser} der 8 Vergleiche", f"bei {k(g['skalar|lqr'], 3)} (Skalar) und {k(g['wagen|lqr'], 3)} (Wagen)")
    o = T.abschnitt("optimum_grenze")
    assert o["k"][0] < o["k_bester_mit"] < o["k"][-1]                      # nicht am Rand des Gitters
    for schritt in C.SCHRITTE:                       # auch mit angelegter Aktion wird der Skalar bei längerem Lernen schlechter
        assert g[f"skalar|{schritt}|angelegt|{C.BUDGET_LANG}"]["median"] > g[f"skalar|{schritt}|angelegt|{C.BUDGET}"]["median"]
    steht(f"bei k = {k(o['k_bester_mit'], 1)} am kleinsten", f"ohne Würfeln bei k = {k(o['k_bester_ohne'])}",
          f"das {k(o['j_ohne_beim_besten_mit'], 3)}-Fache")

# ------------------------------------------------------------------ andere Zufalls-Seeds, Aussagen der App

def test_andere_zufalls_seeds():
    """Die Nebensätze der README zu den Zufalls-Seeds 2000 bis 4000: gleiche Schrittweiten wie im Messlauf."""
    st = w.wagen()
    ohne = T.lernen("wagen", C.BUDGET, "fest", "ohne", 0.3)["alpha"]
    instabil_ohne, fest10, norm10, null = [], [], [], []
    for seed in (2000, 3000, 4000):
        instabil_ohne.append(M.kurve(st, "nah", "fest", "ohne", 0.3, ohne, C.BUDGET, seed=seed)["instabil"])
        f, n = (M.kurve(st, "nah", s, "quad", 0.3, T.e2_zeile("nah", 0.3, s, 10.0)["alpha"], C.BUDGET, seed=seed) for s in C.SCHRITTE)
        fest10.append(round(f["instabil"] * C.LAEUFE_MESSUNG))
        assert n["instabil"] == 0.0
        norm10.append(n["unterwegs"])
        f0, n0 = (M.kurve(st, "null", s, "quad", 0.3, T.e2_zeile("null", 0.3, s, 1.0)["alpha"], C.BUDGET, seed=seed) for s in C.SCHRITTE)
        null.append(f0["instabil"])
        assert n0["instabil"] == 0.0
    steht(f"und derselben Schrittweite {min(instabil_ohne) * 100:.0f} bis {anteil(max(instabil_ohne))}",
          f"werden fest {min(fest10)} oder {max(fest10)} Läufe instabil, normiert unterwegs {min(norm10) * 100:.0f} bis {anteil(max(norm10))}")
    assert {anteil(x) for x in null} == {"16 %"}
    steht("mit den Zufalls-Seeds 2000 bis 4000 sind es 16 %")


def test_nicht_vorangekommene_laeufe_an_der_skalaren_strecke():
    """App: 90-%-Quantil = Start heißt Läufe am Ende an der Startregel oder dahinter; sie haben sich unterwegs bewegt."""
    st = w.skalar()
    start = M.ex.verhaeltnis_viele(st, M.start_regel(st, "nah")[None])[0]
    assert round(float(start), 3) == 1.164
    z = T.lernen("skalar", C.BUDGET, "norm", "ohne", 1.0)
    assert z["q90"] == pytest.approx(start, abs=1e-4)
    schritte = [C.T * C.E * i for i in range(1, C.BUDGET // (C.T * C.E) + 1)]
    aus = M.lauf(st, "nah", schritte, C.SEED_MESSUNG, C.LAEUFE_MESSUNG, sigma=1.0, alpha=z["alpha"], schritt="norm", basis="ohne")
    weg = np.stack([aus[b][:, 0, 0] for b in schritte]) - M.start_regel(st, "nah")[0, 0]
    zurueck = M.ex.verhaeltnis_viele(st, aus[C.BUDGET]) >= start - 1e-9
    assert zurueck.sum() >= 4 and np.abs(weg).max(axis=0)[zurueck].min() > 3 * z["alpha"]


def test_streuung_sinkt_im_median_aber_nicht_in_jedem_lauf():
    sz = T.abschnitt("streuung")
    for s in C.SCHRITTE:
        for a in (0.003, 0.03, 0.3):
            assert sz[f"{s}|{a}|{C.BUDGET_LANG}"]["sigma"] < sz[f"{s}|{a}|{C.BUDGET}"]["sigma"] < 1.0
    st, verlauf = w.wagen(), []
    K = M.v.reinforce(st, M.start_regel(st, "nah"), [C.BUDGET_LANG], np.arange(C.LAEUFE_MESSUNG), C.SEED_MESSUNG, sigma=1.0, alpha=0.01, T=C.T,
                      E=C.E, schritt="fest", basis="quad", sigma_lernen=0.03, verlauf=verlauf)[C.BUDGET_LANG]
    hoch = verlauf[-1][1] > 1.0
    assert hoch.any() and not np.isfinite(M.v.kosten_verhaeltnis(st, K)[hoch]).any()


def test_gewuerfelte_balken_derselben_basislinie_meist_kuerzer():
    zellen = T.abschnitt("grenze_gradient").values()
    assert sum(abs(z["quad|gewuerfelt"][0]) < abs(z["exakt"]) for z in zellen) >= len(zellen) - 2


# ------------------------------------------------------------------ sonstige Angaben

def test_modellangaben_der_readme_sind_die_der_strecken():
    wagen, skalar = w.wagen(), w.skalar()
    assert wagen.A.tolist() == [[1.0, 1.0], [0.0, 1.0]] and wagen.B.tolist() == [[0.0], [1.0]] and wagen.s == 0.2
    assert skalar.A.tolist() == [[1.0]] and skalar.B.tolist() == [[1.0]] and skalar.s == 0.5
    steht("A = [[1, 1], [0, 1]], B = [0; 1]", "w ~ N(0, 0,2²)", "x′ = x + u + w mit w ~ N(0, 0,5²)")


def test_readme_hat_keine_offenen_platzhalter():
    assert not re.findall(r"\{\{|TODO", README)
