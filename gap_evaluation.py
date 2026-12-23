"""Kennzahlen, Verdikt-Logik und die live gerechneten Teile. Verdikte sind reine Funktionen (Art, Text): die App ruft st.<Art>(Text),
der Test prüft jede Schwelle und jede genannte Zahl an von Hand gesetzten Werten."""

import numpy as np

import gap_constants as C
import gap_exakt as ex
import gap_schaetzer as sc
import gap_welt as w


# ------------------------------------------------------------------ Zahlen als Text

def komma(x, stellen: int = 2) -> str:
    return f"{x:.{stellen}f}".replace(".", ",")


def ganz(n) -> str:
    """Ganze Zahl mit Leerzeichen als Tausendertrennung."""
    return f"{int(round(n)):,}".replace(",", " ")


def prozent(anteil: float, stellen: int = 0) -> str:
    return f"{komma(100 * anteil, stellen)} %"


def jj(x) -> str:
    """J/J* als Text; instabil heißt „instabil“."""
    if x is None or not np.isfinite(x):
        return "instabil"
    return komma(x, 3) if x < 10 else ganz(x)


def num_kurz(x) -> str:
    """Rauschen und ähnliche Größen: grob genug, um nichts vorzutäuschen."""
    if x >= 100:
        return ganz(x)
    return komma(x, 1) if x >= 10 else komma(x, 2)


# ------------------------------------------------------------------ Experiment 1 (live)

def wagen_start():
    st = w.wagen()
    return st, C.START_FAKTOR * w.riccati(st)[1]


def analyse_rauschen(sigma: float, basis: str, episoden: int, seed: int, n_stapel: int | None = None) -> dict:
    """Wolke von n_stapel Gradientenschätzungen um den exakten Gradienten (Wagen, K = 0,6·K*, T = 20) und der Anteil der Schätzungen,
    deren Schritt mit der „besten“ Schrittweite (am exakten Gradienten bestimmt) die Regelung kippt."""
    n_stapel = C.N_STAPEL[episoden] if n_stapel is None else n_stapel
    st, K = wagen_start()
    g_exakt = ex.gradient(st, K, sigma, C.T)
    alpha = ex.bester_schritt(st, K, sigma, C.T, g_exakt)
    g = sc.viele_stapel(st, K, sigma, C.T, episoden, n_stapel, seed, basis)
    stabil = ex.stabil_viele(st, K[None] - alpha * g)
    mittel = g.mean(axis=0)
    return {"g": g.reshape(n_stapel, 2), "g_exakt": g_exakt.ravel(), "mittel": mittel.ravel(), "alpha": alpha, "stabil": stabil,
            "rel": sc.relatives_rauschen(g, g_exakt), "kippt": float(np.mean(~stabil)),
            "laenge": float((mittel * g_exakt).sum() / (g_exakt ** 2).sum()), "K": K.ravel()}


def verdict_rauschen(rel: float, kippt: float, episoden: int) -> tuple[str, str]:
    """rel = E|g - g*|²/|g*|² je Stapel; kippt = Anteil der Schritte, die die Regelung instabil machen."""
    laut = "größer als der Gradient selbst" if rel >= 1 else "kleiner als der Gradient selbst"
    kopf = f"Aus {episoden} Episoden ist das Rauschen der Richtung **{laut}** (mittlerer quadrierter Fehler {num_kurz(rel)}-mal |g*|²). "
    if kippt > C.ANTEIL_KIPPT_DEUTLICH:
        return "warning", kopf + f"Der Schritt, der mit dem exakten Gradienten der beste wäre, **kippt die Regelung in {prozent(kippt, 1)}** der Fälle."
    if kippt > 0:
        return "info", kopf + f"Der Schritt, der mit dem exakten Gradienten der beste wäre, kippt die Regelung nur in {prozent(kippt, 1)} der Fälle."
    return ("success" if rel < 1 else "info"), kopf + "Keine der Schätzungen hier macht mit diesem Schritt die Regelung instabil."


# ------------------------------------------------------------------ Experiment 2 (aus der Messreihe)

def verdict_schritte(median_fest: float, kippt_fest: float, median_norm: float, kippt_norm: float, stabiler_start: bool = True) -> tuple[str, str]:
    """median_*: Median J/J* am Ende (inf = instabil); kippt_*: Anteil der Läufe, die unterwegs (bei instabilem Start: am Ende) instabil sind."""
    wann = "instabil geworden" if stabiler_start else "am Ende instabil"
    zahlen = (f" (Median J/J*: fest {jj(median_fest)}, normiert {jj(median_norm)}; {wann}: fest {prozent(kippt_fest)}, "
              f"normiert {prozent(kippt_norm)} der Läufe)")
    if kippt_fest > 0 and kippt_norm > 0:
        kopf = "**Beide Schrittarten kippen** in einem Teil der Läufe." if stabiler_start else "**Bei beiden Schrittarten bleiben Läufe instabil.**"
        return "warning", kopf + zahlen
    if kippt_fest > 0:
        kopf = "**Nur der feste Schritt kippt** die Regelung." if stabiler_start else "**Nur beim festen Schritt bleiben Läufe instabil.**"
        return "warning", kopf + zahlen
    if kippt_norm > 0:
        kopf = "**Nur der normierte Schritt kippt** die Regelung." if stabiler_start else "**Nur beim normierten Schritt bleiben Läufe instabil.**"
        return "warning", kopf + zahlen
    ruhig = "Keine kippt" if stabiler_start else "Am Ende ist kein Lauf instabil"
    f, n = median_fest - 1.0, median_norm - 1.0
    if f <= C.ERREICHT and n <= C.ERREICHT:
        return "success", f"**Beide Schrittarten tragen**: {ruhig[0].lower()}{ruhig[1:]}, und beide kommen am Ende nahe an die beste Regel." + zahlen
    if n > 2 * max(f, 0.005):
        return "info", f"**{ruhig}, aber der normierte Schritt bleibt zurück.**" + zahlen
    if f > 2 * max(n, 0.005):
        return "info", f"**{ruhig}, aber der feste Schritt bleibt zurück.**" + zahlen
    return "info", f"**{ruhig}, und beide bleiben ähnlich weit zurück.**" + zahlen


# ------------------------------------------------------------------ Experiment 3 (aus der Messreihe)

def fall_basis(exakt: float, gewuerfelt, angelegt) -> str:
    """Einordnung der angelegten Aktion im Score gegen den exakten Gradienten; gewuerfelt/angelegt = [Mittel, Standardfehler]."""
    (mg, sg), (ma, sa) = gewuerfelt, angelegt
    if abs(ma - mg) <= max(0.25 * abs(mg), 2 * np.hypot(sg, sa)):
        return "kaum"
    if abs(exakt) > 2 * sa and abs(ma) <= 2 * sa:
        return "verloren"
    if np.sign(ma) != np.sign(exakt) and abs(ma) > 2 * sa:
        return "vorzeichen"
    return "verschoben"


FALL_TEXT = {"kaum": "kaum Unterschied zur gewürfelten", "verschoben": "deutlich anders als die gewürfelte", "verloren": "die Richtung ist im Rauschen verloren",
             "vorzeichen": "**das Vorzeichen ist falsch**"}


def verdict_grenze(exakt: float, anteil_geklemmt: float, gew_fremd, ang_fremd, gew_selbst, ang_selbst) -> tuple[str, str]:
    """Beide Fassungen der quadratischen Basislinie: aus dem Nachbarstapel (kennt den Stapel nicht) und aus demselben Stapel."""
    if anteil_geklemmt < C.GEKLEMMT_KAUM:
        return "success", (f"**Die Grenze greift kaum** ({prozent(anteil_geklemmt, 1)} der Aktionen werden abgeschnitten): angelegt und gewürfelt "
                           f"liefern mit der quadratischen Basislinie fast dieselbe Richtung.")
    fremd, selbst = fall_basis(exakt, gew_fremd, ang_fremd), fall_basis(exakt, gew_selbst, ang_selbst)
    text = (f"{prozent(anteil_geklemmt, 0)} der Aktionen werden abgeschnitten. Exakter Gradient {komma(exakt, 3)}. "
            f"**Basislinie aus dem Nachbarstapel:** gewürfelt {komma(gew_fremd[0], 3)}, angelegt {komma(ang_fremd[0], 3)}; {FALL_TEXT[fremd]}. "
            f"**Basislinie aus demselben Stapel:** gewürfelt {komma(gew_selbst[0], 3)}, angelegt {komma(ang_selbst[0], 3)}; {FALL_TEXT[selbst]}.")
    if fremd == "kaum" and selbst == "kaum":
        return "success", text
    if fremd in ("vorzeichen", "verloren") or selbst in ("vorzeichen", "verloren"):
        return "warning", text
    return "info", text


# ------------------------------------------------------------------ Experiment 4 (aus der Messreihe)

def verdict_sigma(rel: dict, basis: str) -> tuple[str, str]:
    """rel: {sigma: relatives Rauschen}. σ „zählt“, wenn das Rauschen über die gemessenen sigma um mehr als das 3-Fache schwankt."""
    hoch = max(rel, key=rel.get)
    tief = min(rel, key=rel.get)
    verhaeltnis = rel[hoch] / rel[tief]
    mit_name = "ohne Basislinie" if basis == "ohne" else f"mit der Basislinie „{C.BASIS_NAMEN[basis]}“"
    if verhaeltnis >= C.RAUSCHEN_ZAEHLT:
        return "warning", (f"**σ zählt**: {mit_name} ist das relative Rauschen bei σ = {komma(hoch, 2)} das {num_kurz(verhaeltnis)}-Fache von dem bei "
                           f"σ = {komma(tief, 2)}.")
    return "info", (f"**σ zählt wenig**: {mit_name} schwankt das relative Rauschen über die gemessenen σ nur um das {komma(verhaeltnis, 1)}-Fache "
                    f"({num_kurz(rel[tief])} bis {num_kurz(rel[hoch])}).")


# ------------------------------------------------------------------ Kopfzeile

def verdict_kern(median_fest: float, median_norm: float, start: float, kipp_min: float, kipp_max: float) -> tuple[str, str]:
    """Die Kernfrage: lernt man die Zahl direkt, und wie sicher ist ein einzelner Schritt?"""
    text = (f"**Ja, die Zahl lässt sich direkt lernen:** mit auf Zufalls-Seed 500 abgestimmter Schrittweite liegt der Median nach "
            f"{ganz(C.BUDGET)} Schritten bei J/J* = {jj(median_fest)} (fest) und {jj(median_norm)} (normiert), Start {jj(start)}. "
            f"**Aber ein einzelner Schritt kann die Regelung kippen:** aus {C.E} Episoden mit quadratischer Basislinie aus demselben Stapel "
            f"tut der Schritt, der mit dem exakten Gradienten der beste wäre, das in {prozent(kipp_min)} bis {prozent(kipp_max)} der Fälle "
            f"(σ = 0,1, 0,3 und 1).")
    return "info", text


# ------------------------------------------------------------------ wachsendes Beispiel (live)

BEISPIEL_EPISODEN = (1, 4, 16, 64, 256, 1024)


def beispiel_episode(sigma: float, seed: int, t_max: int = C.T) -> dict:
    """Eine Episode am Wagen mit K = 0,6·K*: Mittel -Kx, gewürfelte Aktion und Kosten je Schritt."""
    st, K = wagen_start()
    X, U, _, Cc = w.episode(st, K, sigma, t_max, seed, np.array([0]), 0)
    mittel = w.linear(K, X[0, :-1])[:, 0]
    return {"mittel": mittel, "aktion": U[0, :, 0], "kosten": Cc[0], "ort": X[0, :-1, 0], "K": K.ravel()}


def beispiel_wachsen(sigma: float, seed: int) -> dict:
    """Die Schätzung aus immer mehr Episoden (ein Stapel mit N Episoden, quadratische Basislinie) gegen den exakten Gradienten."""
    st, K = wagen_start()
    g_exakt = ex.gradient(st, K, sigma, C.T).ravel()
    zeilen = []
    for n in BEISPIEL_EPISODEN:
        g = sc.stapel(st, K, sigma, C.T, n, 1, seed, "quad")[0].ravel()
        zeilen.append({"episoden": n, "schritte": n * C.T, "g": g, "fehler": float(np.linalg.norm(g - g_exakt) / np.linalg.norm(g_exakt))})
    return {"g_exakt": g_exakt, "zeilen": zeilen}
