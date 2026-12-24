"""Die Zahl direkt lernen – interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Eine stetige Aktion lernen: um die lineare Regel u = -Kx würfeln und die Gewichte zu den günstigen Würfen schieben (Gauß-Politik, REINFORCE).
Gemessen wird gegen die ausrechenbar beste Regel. Die Lernläufe und die Messreihen liegen vorgerechnet in `gap_daten.json`
(Neuberechnung: `tools/gap_erzeugen.py`), die Wolke der Experimente 1 wird live gerechnet.

Lauffähig mit: streamlit run app.py
"""

# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")       # ein BLAS-Thread vor dem ersten numpy-Import: gleiche Rundung auf jedem Rechner
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import modul_frisch

modul_frisch.aktualisieren(__file__)      # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import streamlit as st

import gap_constants as C
import gap_evaluation as ev
import gap_hand as H
import gap_tabelle as T
from gap_evaluation import ganz, jj, komma, num_kurz, prozent
from gap_layout import dunkles_design, kopf_css
from gap_pdf_export import bericht
from gap_presets import (
    init_session_state_defaults,
    load_permalink_settings,
    randomize_seed,
    sidebar_presets,
    sync_query_params,
)
from gap_visualization import figur_episode, figur_grenze, figur_kurven, figur_rauschen, figur_wachsen, figur_wolke

modul_frisch.aktualisieren(__file__)      # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="Die Zahl direkt lernen – Sebastian Hanisch", layout="wide")


@st.cache_data(show_spinner=False)
def _rauschen(sigma, basis, episoden, seed):
    return ev.analyse_rauschen(sigma, basis, episoden, seed)


@st.cache_data(show_spinner=False)
def _wachsen(sigma, seed):
    return ev.beispiel_wachsen(sigma, seed)


@st.cache_data(show_spinner=False)
def _episode(sigma, seed):
    return ev.beispiel_episode(sigma, seed)


def _zahl(x):
    return komma(x, 3).rstrip("0").rstrip(",")


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in gap_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🎲 Die Zahl direkt lernen")

st.markdown(
    """
Ein Wagen soll eine **Zahl** wählen, nämlich wie stark er beschleunigt. Statt die Zahl in Stufen zu zerlegen, lernt er eine **Regel** u = −Kx direkt: Er **würfelt** um den Wert der Regel
und schiebt die **Gewichte** K zu den Würfen, die günstig waren. Diese Demo zeigt, wann das trägt, wie **laut** die Richtung aus wenigen Episoden ist und was an einer **Stellgrenze** zählt.

Weiter unten: **Vom Wurf zur Richtung**, die Experimente **Wie laut ist die Richtung?**, **Fester oder normierter Schritt?**, **Stellgrenze** und **Wann ist σ egal?**, dann
**Wo die Annahmen enden** und die **Mathematische Formulierung**.
"""
)

with st.expander("So funktioniert Die Zahl direkt lernen", expanded=True):
    st.markdown(
        """
1. **Stetige Aktion:** Die Aktion ist eine Zahl u, keine Auswahl aus ein paar Knöpfen. Beim Wagen ist der Zustand x = (Ort, Geschwindigkeit) und u die Beschleunigung; das Ziel ist der Ursprung. Die Kosten je
Schritt sind x₁² + x₂² + u², und eine Störung schiebt den Wagen bei jedem Schritt ein wenig weg. Eine **skalare** Strecke (eine Abweichung, eine Korrektur) kommt in Experiment 3 vor.
2. **Regel und Gewicht:** Die Regel ist u = −(k₁·x₁ + k₂·x₂). Die zwei Zahlen k₁, k₂ sind die **Gewichte** K. Bei festem σ ist mehr nicht zu lernen.
3. **Würfeln:** Beim Lernen wird u = −Kx + σ·ε gespielt, mit einem Zufallswert ε aus der Standardnormalverteilung und der **Streuung** σ. Vier **Episoden** zu 20 Schritten (80 Schritte) liefern eine
geschätzte Richtung g: je Schritt „wie stark ε von 0 abwich“ mal „wie teuer es danach war“, abzüglich einer **Basislinie** (dem, was man ohnehin erwartet hätte).
4. **Schritt:** K wird gegen g verschoben. **Fest** heißt K − α·g, **normiert** heißt K − α·g/|g| (immer die Länge α).
5. **J/J\\*:** die mittleren Kosten je Schritt der gelernten Regel **ohne Würfeln**, geteilt durch die der besten Regel. Die beste Regel K\\* lässt sich hier ausrechnen, weil die Strecke bekannt ist;
der Lerner selbst sieht nur Zustände und Kosten. J/J\\* = 1 ist bestmöglich, **instabil** heißt: die Werte wachsen ohne Grenze.
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Experiment 1: Wie laut?")
    sigma1 = st.select_slider("Streuung σ", options=C.SIGMA_WERTE, key="sigma1_wahl", format_func=_zahl,
                              help="Wie weit um die Regel gewürfelt wird. Gilt auch für die Abschnitte „Vom Wurf zur Richtung“.")
    basis = st.selectbox("Basislinie", options=C.BASEN, key="basis_wahl", format_func=C.BASIS_NAMEN.get,
                         help="Was von den Restkosten abgezogen wird, bevor die Richtung gebildet wird.")
    episoden = st.select_slider("Episoden je Schätzung", options=C.E1_EPISODEN, key="episoden_wahl", format_func=ganz)
    st.header("⚙️ Experiment 2: Schritt")
    start = st.selectbox("Start", options=C.STARTS, key="start_wahl", format_func=C.START_NAMEN.get)
    faktor = st.select_slider("Schrittweite als Vielfaches der abgestimmten", options=C.ALPHA_FAKTOREN, key="faktor_wahl", format_func=_zahl,
                              help="Für jede Schrittart, jeden Start und jedes σ ist eine Schrittweite α auf Zufalls-Seed 500 abgestimmt; der Regler vervielfacht sie.")
    sigma2 = st.select_slider("Streuung σ beim Lernen", options=C.E2_SIGMA, key="sigma2_wahl", format_func=_zahl)
    st.header("⚙️ Experiment 3: Stellgrenze")
    um = st.select_slider("Stellgrenze u_max (|u| ≤ u_max)", options=C.U_MAXE, key="um_wahl", format_func=_zahl)
    sigma3 = st.select_slider("Streuung σ (Stellgrenze)", options=C.E3_SIGMA, key="sigma3_wahl", format_func=_zahl)
    k3 = st.select_slider("Gewicht k der Regel u = −kx", options=C.E3_K, key="k3_wahl", format_func=_zahl,
                          help="0,618 ist die beste Regel ohne Grenze.")
    st.header("⚙️ Experiment 4: σ egal?")
    stoer = st.select_slider("Störung s der Strecke", options=C.STOERUNGEN, key="stoer_wahl", format_func=_zahl)
    basis4 = st.selectbox("Basislinie (fett im Bild)", options=C.BASEN, key="basis4_wahl", format_func=C.BASIS_NAMEN.get)
    st.header("⚙️ Zufall")
    seed = st.number_input("Zufalls-Seed", 0, C.SEED_MAX, key="seed_input", step=1,
                           help="Gilt für die live gerechneten Würfe (Vom Wurf zur Richtung, Experiment 1). Die vorgerechneten Messreihen nutzen Zufalls-Seed 1000.")
    st.button("🎲 Neuer Zufalls-Seed", width="stretch", on_click=randomize_seed)

sync_query_params({"sigma1_wahl": sigma1, "basis_wahl": basis, "episoden_wahl": episoden, "start_wahl": start, "faktor_wahl": faktor,
                   "sigma2_wahl": sigma2, "um_wahl": um, "sigma3_wahl": sigma3, "k3_wahl": k3, "stoer_wahl": stoer, "basis4_wahl": basis4,
                   "seed_input": int(seed)})

sigma1, episoden, faktor, sigma2 = float(sigma1), int(episoden), float(faktor), float(sigma2)

# --- Ergebnis ------------------------------------------------------------------------------------------------------------------------------

z_fest, z_norm = T.e2_zeile(start, sigma2, "fest", faktor), T.e2_zeile(start, sigma2, "norm", faktor)
st.markdown("## 🎯 Ergebnis")
m1, m2, m3 = st.columns(3)
m1.metric("J/J* am Start", jj(T.inf(z_fest["start"])), delta=C.START_NAMEN[start], delta_color="off")
m2.metric("J/J* nach 16 000 Schritten, fest", jj(T.inf(z_fest["median"])), delta=f"Median aus {C.LAEUFE_MESSUNG} Läufen", delta_color="off")
m3.metric("J/J* nach 16 000 Schritten, normiert", jj(T.inf(z_norm["median"])), delta=f"Median aus {C.LAEUFE_MESSUNG} Läufen", delta_color="off")
st.caption(
    f"Wagen, Start {C.START_NAMEN[start]}, σ = {_zahl(sigma2)}, Schrittweite {_zahl(faktor)}-mal die abgestimmte; die Werte folgen den Reglern von Experiment 2."
)

st.markdown("## ❓ Kernfrage: Lernt man die Zahl direkt, und wie sicher ist ein einzelner Schritt?")
kern_fest, kern_norm = T.e2_zeile("nah", 0.3, "fest", 1.0), T.e2_zeile("nah", 0.3, "norm", 1.0)
kipps = [T.schritt("wagen", 0.6, s, C.E)["fest"] for s in (0.1, 0.3, 1.0)]
kern_art, kern_text = ev.verdict_kern(T.inf(kern_fest["median"]), T.inf(kern_norm["median"]), T.inf(kern_fest["start"]), min(kipps), max(kipps))
getattr(st, kern_art)(kern_text)
st.caption("Voreinstellung: Wagen, Start 0,6·K*, σ = 0,3 für die Lernläufe.")

# Der PDF-Bericht sammelt die Verdikte, die weiter unten entstehen; er wird erst auf Klick erzeugt.
pdf_bereich = st.container()

st.markdown("---")

# --- Vom Wurf zur Richtung -------------------------------------------------------------------------------------------------------------------

st.subheader("🧩 Vom Wurf zur Richtung")
st.markdown(
    "**Von Hand, zwei Würfe.** Ein Schritt x′ = x + u, Kosten x′² + u², Start x = 1, Regel u = −k mit k = ¼ und σ = ½. Gewürfelt wird nur ε = +1 oder ε = −1 (statt der Glockenkurve). "
    "Die Schätzung je Wurf ist −ε·(Kosten − b)/σ mit der Basislinie b."
)
kosten_plus, kosten_minus = H.kosten(H.aktion(1)), H.kosten(H.aktion(-1))
mittel_kosten = (kosten_plus + kosten_minus) / 2
st.table([
    {"Wurf ε": "+1", "Aktion u": komma(float(H.aktion(1)), 2), "Kosten": komma(float(kosten_plus), 3),
     "Schätzung ohne Basislinie": komma(float(H.schaetzwert(1, 0)), 2), "Schätzung mit b = 9/8": komma(float(H.schaetzwert(1, mittel_kosten)), 2)},
    {"Wurf ε": "−1", "Aktion u": komma(float(H.aktion(-1)), 2), "Kosten": komma(float(kosten_minus), 3),
     "Schätzung ohne Basislinie": komma(float(H.schaetzwert(-1, 0)), 2), "Schätzung mit b = 9/8": komma(float(H.schaetzwert(-1, mittel_kosten)), 2)},
])
g_eins = H.schaetzwert(1, 0)
st.markdown(
    f"Das Mittel beider Schätzungen ist in beiden Spalten **{komma(float(H.mittelwert(0)), 0)}**, das ist genau die Ableitung der erwarteten Kosten nach k. Ohne Basislinie streuen die Werte weit, mit b = 9/8 "
    f"(dem Mittel der Kosten) liegen beide auf −1. **Ein Schritt aus nur dem ersten Wurf** mit α = 1: fest k = ¼ + {komma(float(-g_eins), 2)} = **{komma(float(H.fester_schritt(g_eins)), 2)}**, und "
    f"stabil ist diese Strecke nur für 0 < k < 2; normiert k = **{komma(float(H.normierter_schritt(g_eins)), 2)}**, das bleibt stabil."
)

ep = _episode(sigma1, int(seed))
st.markdown(f"**Eine Episode am Wagen** (Regel 0,6·K* = ({komma(ep['K'][0], 3)}; {komma(ep['K'][1], 3)}), σ = {_zahl(sigma1)}, Zufalls-Seed {int(seed)}).")
st.plotly_chart(figur_episode(ep["mittel"], ep["aktion"]), width="stretch", key="bild_episode")
st.caption(f"Die Linie ist, was die Regel will, die Punkte sind, was gespielt wurde. Kosten der Episode: {komma(float(ep['kosten'].sum()), 2)} über {C.T} Schritte.")

wa = _wachsen(sigma1, int(seed))
st.markdown("**Aus immer mehr Episoden** wird die geschätzte Richtung (hier mit der quadratischen Basislinie) dem exakten Gradienten ähnlicher.")
st.plotly_chart(figur_wachsen(wa["g_exakt"], wa["zeilen"]), width="stretch", key="bild_wachsen")
st.table([{"Episoden": ganz(z["episoden"]), "Schritte": ganz(z["schritte"]), "Abstand zum exakten Gradienten / seine Länge": komma(z["fehler"], 2)} for z in wa["zeilen"]])
st.caption("Jede Zeile ist eine eigene Stichprobe (ein Stapel). Der Abstand sinkt nicht in jeder Zeile: Zufall kann eine kleine Stichprobe zufällig gut treffen.")

st.markdown("---")

# --- Experiment 1 ---------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Wie laut ist die Richtung?")
st.caption(f"Regler: Streuung σ, Basislinie, Episoden. {ganz(C.N_STAPEL[episoden])} unabhängige Schätzungen am Wagen, Regel 0,6·K*, Zufalls-Seed {int(seed)}.")
with st.spinner("Schätzungen werden gerechnet …"):
    a1 = _rauschen(sigma1, basis, episoden, int(seed))
art1, text1 = ev.verdict_rauschen(a1["rel"], a1["kippt"], episoden)
getattr(st, art1)(text1)
fig1, aussen = figur_wolke(a1)
st.plotly_chart(fig1, width="stretch", key="bild_wolke")
st.caption(
    f"Jeder Punkt ist eine Schätzung g aus {episoden} Episoden ({episoden * C.T} Schritte). Der Stern ist der exakte Gradient, die Raute das Mittel aller Schätzungen (Länge {komma(a1['laenge'], 2)} "
    f"in Richtung des exakten, 1 wäre gleich lang). Rot: der beste Schritt α = {komma(a1['alpha'], 3)} (mit dem exakten Gradienten bestimmt) kippt, auf diese Schätzung angewandt, die Regelung. "
    f"{aussen} Punkte liegen außerhalb des Ausschnitts."
)

st.markdown("---")

# --- Experiment 2 ---------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Fester oder normierter Schritt?")
st.caption(f"Regler: Start, Vielfaches der Schrittweite, σ. {C.LAEUFE_MESSUNG} Läufe zu 16 000 Schritten, quadratische Basislinie, vorgerechnet mit Zufalls-Seed 1000.")
art2, text2 = ev.verdict_schritte(T.inf(z_fest["median"]), z_fest["unterwegs"], T.inf(z_norm["median"]), z_norm["unterwegs"], start == "nah")
getattr(st, art2)(text2)
st.plotly_chart(figur_kurven({f"fest, α = {komma(z_fest['alpha'], 5).rstrip('0')}": (z_fest, C.COLOR_FEST),
                              f"normiert, α = {komma(z_norm['alpha'], 5).rstrip('0')}": (z_norm, C.COLOR_NORM)}), width="stretch", key="bild_kurven")
st.caption(
    "„Fest“ und „normiert“ benutzen α verschieden: beim festen Schritt ist α·|g| die Länge, beim normierten α selbst. Deshalb hat jede Schrittart ihre eigene abgestimmte Zahl. "
    "Werte über 100 sind im oberen Bild abgeschnitten; bei instabilem Start zählt „instabil geworden“ nur den Stand am Ende. "
    "Mit anderen Zufalls-Seeds kann bei zehnfacher Schrittweite auch der normierte Schritt unterwegs kippen (σ = 0,3)."
)
with st.expander("Läufe mit abgestimmter Schrittweite (Wagen und Skalar, Start 0,6·K*)"):
    zeilen = []
    for strecke in ("wagen", "skalar"):
        for schritt in C.SCHRITTE:
            for bas in ("ohne", "zeit", "quad"):
                for sig in C.E2_SIGMA:
                    r = T.lernen(strecke, C.BUDGET, schritt, bas, sig)
                    zeilen.append({"Strecke": strecke, "Schritt": schritt, "Basislinie": bas, "σ": _zahl(sig), "Median": jj(T.inf(r["median"])),
                                   "90 % höchstens": jj(T.inf(r["q90"])), "unterwegs instabil": prozent(r["unterwegs"])})
    st.table(zeilen)
    st.caption(
        "16 000 Schritte, Schrittweite auf Zufalls-Seed 500 abgestimmt, Messung auf 1000 mit 32 Läufen. Bei der skalaren Strecke hat die Regel nur ein Gewicht, ein normierter Schritt ist dann "
        "immer ±α: Ist das 90-%-Quantil gleich dem Wert des Starts (1,164), liegen Läufe am Ende wieder an der Startregel oder dahinter: Sie sind nicht vorangekommen."
    )
with st.expander("Und wenn σ mitgelernt wird?"):
    st.markdown(
        "Die Streuung kann selbst ein Gewicht sein (gelernt wird log σ). Hier startet σ bei 1; die Schrittweiten sind **nicht abgestimmt** (fest 0,01, normiert 0,03)."
    )
    sz = T.abschnitt("streuung")
    st.table([{"Schritt": s, "Schrittweite für σ": _zahl(a), "Schritte": ganz(b), "σ (Median)": komma(sz[f"{s}|{a}|{b}"]["sigma"], 3),
               "J/J* (Median)": jj(T.inf(sz[f"{s}|{a}|{b}"]["median"])), "instabil": prozent(sz[f"{s}|{a}|{b}"]["instabil"])}
              for s in ("norm", "fest") for a in (0.003, 0.03, 0.3) for b in (C.BUDGET, C.BUDGET_LANG)])
    st.caption("Der Median von σ sinkt in allen Zeilen (Start 1); einzelne instabil gewordene Läufe (fest, 64 000 Schritte) enden mit σ über 1. "
               "Ein kleines σ macht die Richtung am Wagen mit Störung laut (siehe Experiment 4).")

st.markdown("---")

# --- Experiment 3 ---------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Stellgrenze: welche Aktion gehört in den Score?")
st.markdown(
    "Der Antrieb schafft nur |u| ≤ u_max; größere Werte schneidet die Strecke ab, und die Kosten zählen die **angelegte** Aktion. Für die Richtung braucht die Formel, wie stark gewürfelt wurde. Nimmt man "
    "dafür die **gewürfelte** Aktion (vor dem Abschneiden) oder die **angelegte**? Gemessen an der skalaren Strecke x′ = x + u + Störung, Kosten x² + u²."
)
st.caption(f"Regler: u_max, σ, k. Je {ganz(C.E3_STAPEL)} Schätzungen aus {C.E} Episoden, vorgerechnet mit Zufalls-Seed 1000; „exakt“ kommt von einem Zustandsgitter.")
zelle = T.grenze_gradient(k3, sigma3, um)
art3, text3 = ev.verdict_grenze(zelle["exakt"], zelle["geklemmt_anteil"], zelle["quad_fremd|gewuerfelt"], zelle["quad_fremd|angelegt"],
                                zelle["quad|gewuerfelt"], zelle["quad|angelegt"])
getattr(st, art3)(text3)
st.plotly_chart(figur_grenze(zelle, C.E3_BASIS_NAMEN), width="stretch", key="bild_grenze")
st.caption(
    "Balken mit ±2 Standardfehlern. Eine Basislinie aus demselben Stapel verkürzt das Mittel schon ohne jede Grenze (siehe Experiment 1); deshalb ist auch der gewürfelte Balken dort meist kürzer "
    "als der exakte. „Nachbarstapel“ heißt: die Basislinie wird an anderen Episoden angepasst als denen, deren Richtung sie verbessert."
)
with st.expander("Lernläufe an der Stellgrenze (σ = 0,5 fest)"):
    g = T.abschnitt("grenze_lernen")
    st.table([{"Strecke": name, "Schritt": s, "im Score": art, "Schritte": ganz(b), "J/J* (Median)": jj(T.inf(g[f"{st_}|{s}|{art_}|{b}"]["median"])),
               "90 % höchstens": jj(T.inf(g[f"{st_}|{s}|{art_}|{b}"]["q90"]))}
              for st_, name in (("skalar", "Skalar, u_max 0,5"), ("wagen", "Wagen, u_max 0,3")) for s in C.SCHRITTE
              for art_, art in (("gewuerfelt", "gewürfelt"), ("angelegt", "angelegt")) for b in (C.BUDGET, C.BUDGET_LANG)])
    opt = T.abschnitt("optimum_grenze")
    st.markdown(
        f"J/J* gegen die auf einem Gitter bestimmte beste Regel mit denselben Würfen; die bloß abgeschnittene LQR-Regel liegt bei {komma(g['skalar|lqr'], 3)} (Skalar) und {komma(g['wagen|lqr'], 3)} (Wagen). "
        f"**Ein Grund, warum längeres Lernen bei gewürfelter Aktion schlechter sein kann:** Gelernt wird die gewürfelte Regel. Am Skalar (u_max 0,5, σ = 0,5) sind die Kosten über 20 Schritte *mit* Würfeln bei k = {_zahl(opt['k_bester_mit'])} am "
        f"kleinsten; die Kosten *ohne* Würfeln bei k = {_zahl(opt['k_bester_ohne'])}. Mit dem k, das beim Würfeln am besten ist, kostet die Regel ohne Würfeln das {komma(opt['j_ohne_beim_besten_mit'], 3)}-Fache "
        f"ihres besten Werts. Die Zeilen mit angelegter Aktion erklärt das nicht."
    )

st.markdown("---")

# --- Experiment 4 ---------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Wann ist σ egal?")
st.caption("Regler: Störung s, Basislinie (fett). Relatives Rauschen = mittlerer quadrierter Fehler der Schätzung geteilt durch |g*|², Wagen, Regel 0,6·K*, 4 000 Schätzungen je Punkt, vorgerechnet.")
rel = {b: T.rauschen(stoer, b) for b in C.BASEN}
art4, text4 = ev.verdict_sigma(rel[basis4], basis4)
getattr(st, art4)(text4)
st.plotly_chart(figur_rauschen(rel, basis4), width="stretch", key="bild_rauschen")
st.caption("Die gepunktete Linie bei 1 bedeutet: das Rauschen ist so groß wie der Gradient selbst. Ohne Störung entsteht das Rauschen nur aus dem eigenen Würfeln und den zufälligen Startzuständen.")

st.markdown("---")

# --- Grenzen -------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    f"""
| Annahme | Was passiert, wenn sie verletzt ist |
|---|---|
| **Lineare Regel und lineare Strecke** mit quadratischen Kosten | Die Messungen gelten für diese Form, mit oder ohne Stellgrenze. Über neuronale Netze sagt die Demo nichts; DDPG, TD3 und SAC kommen nicht vor. |
| **Stabiler Start** | Bei K = 0 ist der Wagen nicht stabil. Mit abgestimmtem festem Schritt blieben dort {prozent(T.e2_zeile("null", 0.3, "fest", 1.0)["instabil"])} der Läufe instabil (Median J/J* {komma(T.e2_zeile("null", 0.3, "fest", 1.0)["median"], 1)}), beim normierten keiner (Median {jj(T.inf(T.e2_zeile("null", 0.3, "norm", 1.0)["median"]))}); σ = 0,3. |
| **Keine Stellgrenze** | Mit Grenze weiß die lineare Regel nichts davon; die abgeschnittene LQR-Regel liegt am Wagen bei J/J* = {komma(T.abschnitt("grenze_lernen")["wagen|lqr"], 3)} (u_max 0,3). |
| **Kosten beim Lernen** | Gezählt sind nur die Schritte in der Umgebung je Lauf, nicht wie teuer das Würfeln während des Lernens ist. |
| **Vergleichsmaßstab** | J* wird hier mit dem bekannten Modell ausgerechnet. Am echten Gerät gibt es diese Zahl nicht. |
| **Zahl der Gewichte** | Gemessen sind nur ein Gewicht (Skalar) und zwei Gewichte (Wagen); über viele Gewichte ist nichts gemessen. |
"""
)

st.markdown("---")

# --- Mathematik -----------------------------------------------------------------------------------------------------------------------------

with st.expander("📐 Mathematische Formulierung"):
    st.markdown(
        r"""
**Lesehilfe.** Gegeben: eine lineare Strecke mit quadratischen Kosten, die der Lerner nicht kennt, und eine Startregel $K_0$. Gesucht: Gewichte $K$, so dass die mittleren Kosten je Schritt der Regel $u=-Kx$ klein sind.

| Symbol | Bedeutung |
|---|---|
| $x_t$ | Zustand im Schritt $t$ (beim Wagen Ort und Geschwindigkeit) |
| $u_t$ | Aktion (Beschleunigung bzw. Korrektur) |
| $w_t$ | Störung, $N(0, s^2)$ |
| $K$ | Gewichte der Regel |
| $\sigma$ | Streuung des Würfelns |
| $\varepsilon_t$ | Würfelwert, $N(0,1)$ |
| $c_t$ | Kosten des Schritts $t$ |
| $G_t$ | Restkosten ab $t$ bis zum Ende der Episode |
| $b_t$ | Basislinie |
| $T, E$ | Schritte je Episode, Episoden je Schätzung |
| $\alpha$ | Schrittweite |
| $J(K)$, $J^*$ | mittlere Kosten je Schritt der Regel bzw. der besten Regel |

**Strecke und Politik.** $x_{t+1} = A x_t + B(u_t + w_t)$, $c_t = x_t^\top Q x_t + u_t^\top R u_t$, $u_t = -K x_t + \sigma \varepsilon_t$.

**Geschätzte Richtung** (REINFORCE, je Episode die Restkosten $G_t=\sum_{s\ge t} c_s$):
$$g = -\frac{1}{ET}\sum_{\text{Episoden}}\sum_{t=0}^{T-1} \frac{\varepsilon_t\, x_t^\top}{\sigma}\,\big(G_t - b_t\big), \qquad K \leftarrow K - \alpha g \quad \text{oder} \quad K \leftarrow K - \alpha \frac{g}{\lVert g\rVert}.$$

REINFORCE steht hier für ein Verfahren **in Anlehnung an** Williams (1992): Restkosten je Schritt, zwei der Basislinien aus demselben Stapel geschätzt, wahlweise normierte Schritte. Die Sätze der Arbeit werden nicht in Anspruch genommen.

**Basislinien:** keine ($b_t=0$), Zeitmittel der Episoden des Stapels, in $x_t$ quadratische und in der Restzeit lineare Funktion (Kleinste Quadrate am selben Stapel), exakte Restwerte $V_t(x)$. Bei wenigen Episoden verkürzt eine Basislinie aus demselben Stapel das Mittel der Schätzung.

**Was geschätzt wird:** der Gradient der Kosten über $T$ Schritte, $J_T(K) = \frac1T\,\mathbb E\big[\sum_{t<T} c_t\big]$, nicht der stationäre Mittelwert $J(K)$.

**Stellgrenze:** die Strecke erhält $\bar u_t=\mathrm{clip}(u_t)$. Die Formel mit $\varepsilon_t$ (gewürfelt) gehört zu dieser Umgebung; ersetzt man $\varepsilon_t$ durch $(\bar u_t + K x_t)/\sigma$, wird die Schätzung verzerrt.

**Bestmöglich:** $J^* = s^2\,\mathrm{Spur}(B^\top P B)$ mit $P$ aus der Riccati-Gleichung, $K^* = (R+B^\top P B)^{-1}B^\top P A$.

**Literatur.** R. J. Williams: *Simple statistical gradient-following algorithms for connectionist reinforcement learning*, Machine Learning 8, 1992 (in Teilen gelesen).
R. S. Sutton, A. G. Barto: *Reinforcement Learning: An Introduction*, 2. Auflage, MIT Press 2018, Abschnitt 13.7 (in Teilen gelesen, Textfassung).
Y. Fujita, S. Maeda: *Clipped Action Policy Gradient*, 2018, arXiv 1802.07564 (in Teilen gelesen).
M. Fazel u. a.: *Global Convergence of Policy Gradient Methods for the Linear Quadratic Regulator*, 2018, arXiv 1801.05039 (in Teilen gelesen).
        """
    )

with pdf_bereich:
    zeilen_pdf = [("Start", C.START_NAMEN[start]), ("Streuung beim Lernen", _zahl(sigma2)), ("Vielfaches der Schrittweite", _zahl(faktor)),
                  ("J/J* am Start", jj(T.inf(z_fest["start"]))), ("J/J* nach 16 000 Schritten, fest (Median)", jj(T.inf(z_fest["median"]))),
                  ("J/J* nach 16 000 Schritten, normiert (Median)", jj(T.inf(z_norm["median"]))),
                  ("Basislinie (Experiment 1)", C.BASIS_NAMEN[basis]), ("Episoden (Experiment 1)", str(episoden)),
                  ("Relatives Rauschen (Experiment 1)", num_kurz(a1["rel"])), ("Anteil kippender Schritte (Experiment 1)", prozent(a1["kippt"], 1))]
    stand = (sigma1, basis, episoden, start, faktor, sigma2, um, sigma3, k3, stoer, basis4, int(seed))
    if st.button("📄 PDF erstellen", key="pdf_knopf"):
        st.session_state["pdf"] = (bericht("Die Zahl direkt lernen", zeilen_pdf, [kern_text, text1, text2, text3, text4]), stand)
    if st.session_state.get("pdf", (None, None))[1] == stand:
        st.download_button("📥 PDF herunterladen", st.session_state["pdf"][0], file_name="gauss-politik.pdf", mime="application/pdf", key="pdf_laden")

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
