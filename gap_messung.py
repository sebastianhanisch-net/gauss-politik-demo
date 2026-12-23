"""Messreihen der Demo. Jede Funktion rechnet einen Abschnitt von `gap_daten.json`; `tools/gap_erzeugen.py` ruft sie auf und prüft
sie mit `--check`. Alle Würfe kommen aus SplitMix64; Zufalls-Seed 500 stimmt die Schrittweiten ab, Zufalls-Seed 1000 misst.

Instabile Läufe sind `None` (nie eine große Zahl in einem Mittel); Median und q90 sind None, wenn sie auf einen instabilen Lauf fallen."""

import numpy as np

import gap_constants as C
import gap_exakt as ex
import gap_grenze as gr
import gap_schaetzer as sc
import gap_verfahren as v
import gap_welt as w


def num(x, stellen=6):
    """Gerundete Zahl für das JSON; inf/nan werden None."""
    x = float(x)
    return None if not np.isfinite(x) else float(f"{x:.{stellen}g}")


def start_regel(st, start):
    return C.START_FAKTOR * w.riccati(st)[1] if start == "nah" else 0.0 * w.riccati(st)[1]


# ------------------------------------------------------------------ Experiment 1 und 4: Rauschen der Schätzung

def mess_rauschen(n_stapel=4000):
    """Relatives Rauschen E|g - g*|²/|g*|² je Stapel (E Episoden), Wagen mit K = 0,6·K*, je Störung s, Basislinie und sigma."""
    aus = {}
    for s in C.STOERUNGEN:
        st = w.wagen(s=s)
        K = start_regel(st, "nah")
        for sig in C.SIGMA_WERTE:
            g_exakt = ex.gradient(st, K, sig, C.T)
            X, U, eps, Cc = _bahnen_bloecke(st, K, sig, n_stapel)
            for basis in C.BASEN:
                g = _schaetze_bloecke(st, K, sig, X, U, eps, Cc, basis)
                aus.setdefault(f"{s}|{basis}", {})[str(sig)] = num(sc.relatives_rauschen(g, g_exakt))
    return aus


def _bahnen_bloecke(st, K, sigma, n_stapel, E=C.E, block=2000):
    teile, nr, fertig = [], 0, 0
    block = min(block, 65536 // E)
    while fertig < n_stapel:
        teile.append(sc.bahnen(st, K, sigma, C.T, E, min(block, n_stapel - fertig), C.SEED_MESSUNG, nr=nr))
        fertig += teile[-1][0].shape[0]
        nr += 1
    return tuple(list(t) for t in zip(*teile))


def _schaetze_bloecke(st, K, sigma, X, U, eps, Cc, basis, geklemmt=False):
    return np.concatenate([sc.schaetze(st, K, sigma, X[i], U[i], eps[i], Cc[i], basis, geklemmt) for i in range(len(X))])


def mess_mittelwert(n_stapel=40000):
    """Mittel des Schätzers geteilt durch den exakten Gradienten (je Gewicht) und Streuung um den eigenen Mittelwert, 0,6·K*."""
    aus = {}
    for name, fab in (("wagen", w.wagen), ("skalar", w.skalar)):
        st = fab()
        K = start_regel(st, "nah")
        for sig in (0.3, 1.0):
            g_exakt = ex.gradient(st, K, sig, C.T)
            X, U, eps, Cc = _bahnen_bloecke(st, K, sig, n_stapel)
            for basis in ("ohne", "zeit", "quad", "exakt", "zeit_fremd", "quad_fremd"):
                g = _schaetze_bloecke(st, K, sig, X, U, eps, Cc, basis)
                mittel = g.mean(axis=0)
                streuung = float(((g - mittel) ** 2).sum(axis=(1, 2)).mean() / (mittel ** 2).sum())
                kos = float((mittel * g_exakt).sum() / np.sqrt((mittel ** 2).sum() * (g_exakt ** 2).sum()))
                aus[f"{name}|{sig}|{basis}"] = {"verhaeltnis": [num(x) for x in (mittel / g_exakt).ravel()], "kosinus": num(kos),
                                                "streuung": num(streuung)}
    return aus


# ------------------------------------------------------------------ ein einzelner Schritt

def schritt_messen(st, K, sigma, E, seed, n_stapel, basis="quad", g_exakt=None, alpha_stern=None):
    """Kennzahlen eines Schritts K - alpha*g aus E Episoden, alpha = der beste Schritt mit dem exakten Gradienten."""
    g_exakt = ex.gradient(st, K, sigma, C.T) if g_exakt is None else g_exakt
    alpha_stern = ex.bester_schritt(st, K, sigma, C.T, g_exakt) if alpha_stern is None else alpha_stern
    g = sc.viele_stapel(st, K, sigma, C.T, E, n_stapel, seed, basis)
    norm = g / (np.sqrt((g ** 2).sum(axis=(1, 2)))[:, None, None] + 1e-12)
    laenge = alpha_stern * np.linalg.norm(g_exakt)
    anteil = lambda dk: float(np.mean(~ex.stabil_viele(st, K[None] - dk)))
    j_nach = {}
    j0 = w.kosten(st, K) / w.kosten_optimal(st)
    for f in (0.1, 0.25, 0.5, 1.0):
        v_ = ex.verhaeltnis_viele(st, K[None] - f * alpha_stern * g)
        j_nach[str(f)] = num(np.median(np.where(np.isfinite(v_), v_, np.inf)))
    return {"alpha": num(alpha_stern), "start": num(j0), "fest": num(anteil(alpha_stern * g)), "klein": num(anteil(0.1 * alpha_stern * g)),
            "viertel": num(anteil(0.25 * alpha_stern * g)), "norm": num(anteil(laenge * norm)), "j_nach": j_nach,
            "laenge_mittel": num(float((g.mean(0) * g_exakt).sum() / (g_exakt ** 2).sum()))}


def mess_schritt(n_stapel=4000):
    aus = {}
    for name, fab, f0s in (("wagen", w.wagen, (0.6, 0.4, 1.0)), ("skalar", w.skalar, (0.6, 0.3))):
        st = fab()
        K_stern = w.riccati(st)[1]
        for f0 in f0s:
            K = f0 * K_stern
            for sig in (0.1, 0.3, 1.0):
                g_exakt = ex.gradient(st, K, sig, C.T)
                alpha = ex.bester_schritt(st, K, sig, C.T, g_exakt)
                for E in (4, 10, 100):
                    aus[f"{name}|{f0}|{sig}|{E}|1000"] = schritt_messen(st, K, sig, E, 1000, n_stapel, "quad", g_exakt, alpha)
                aus[f"{name}|{f0}|{sig}|4|2000"] = schritt_messen(st, K, sig, 4, 2000, n_stapel, "quad", g_exakt, alpha)
                aus[f"{name}|{f0}|{sig}|4|fremd"] = schritt_messen(st, K, sig, 4, 1000, n_stapel, "quad_fremd", g_exakt, alpha)
    return aus


# ------------------------------------------------------------------ Lernläufe

def lauf(st, start, budgets, seed, laeufe, **kw):
    return v.reinforce(st, start_regel(st, start), budgets, np.arange(laeufe), seed, T=C.T, E=C.E, **kw)


def abstimmen(st, start, schritt, basis, sigma, budget):
    """Schrittweite auf Zufalls-Seed 500 (16 Läufe): wenige instabile Läufe, dann kleinster Median, dann kleinstes q90."""
    erg = []
    for a in C.ALPHA_GITTER[schritt]:
        K = lauf(st, start, [budget], C.SEED_ABSTIMMUNG, C.LAEUFE_ABSTIMMUNG, sigma=sigma, alpha=float(a), schritt=schritt, basis=basis)[budget]
        z = v.kennzahlen(v.kosten_verhaeltnis(st, K))
        erg.append(((z["instabil"] > 0.2, z["median"] if np.isfinite(z["median"]) else 1e300,
                     z["q90"] if np.isfinite(z["q90"]) else 1e300), a))
    return float(min(erg)[1])


def kurve(st, start, schritt, basis, sigma, alpha, budget, seed=C.SEED_MESSUNG, laeufe=C.LAEUFE_MESSUNG):
    """Messlauf mit Kennzahlen am Ende, Anteil je instabil unterwegs und Stützpunkten alle KONTROLL_JE Schritte."""
    je = C.T * C.E
    alle = [je * k for k in range(1, budget // je + 1)]
    aus = lauf(st, start, alle, seed, laeufe, sigma=sigma, alpha=alpha, schritt=schritt, basis=basis)
    Ks = np.stack([aus[b] for b in alle])                                   # (it, L, m, n)
    it, L = Ks.shape[:2]
    werte = ex.verhaeltnis_viele(st, Ks.reshape(it * L, *Ks.shape[2:])).reshape(it, L)
    z = v.kennzahlen(werte[-1])
    stabil_start = bool(ex.stabil_viele(st, start_regel(st, start)[None])[0])
    # "unterwegs instabil": nach dem ersten Schritt; bei instabilem Start zählt nur das Ende
    unterwegs = float(np.mean((~np.isfinite(werte)).any(axis=0))) if stabil_start else z["instabil"]
    punkte = list(range(C.KONTROLL_JE // je - 1, it, C.KONTROLL_JE // je))
    median, instabil = [], []
    for i in punkte:
        zi = v.kennzahlen(werte[i])
        median.append(num(zi["median"], 5))
        instabil.append(num(zi["instabil"], 4))
    return {"alpha": num(alpha), "median": num(z["median"]), "q90": num(z["q90"]), "instabil": num(z["instabil"]),
            "unterwegs": num(unterwegs), "punkte": [(i + 1) * je for i in punkte], "kurve_median": median, "kurve_instabil": instabil,
            "start": num(w.kosten(st, start_regel(st, start)) / w.kosten_optimal(st))}


def mess_e2():
    """Lernkurven für Experiment 2: je Start, sigma und Schrittart die abgestimmte Schrittweite, dann das Vielfache davon (Wagen, quad)."""
    st = w.wagen()
    aus = {}
    for start in C.STARTS:
        for sig in C.E2_SIGMA:
            for schritt in C.SCHRITTE:
                alpha = abstimmen(st, start, schritt, "quad", sig, C.BUDGET)
                for f in C.ALPHA_FAKTOREN:
                    aus[f"{start}|{sig}|{schritt}|{f}"] = kurve(st, start, schritt, "quad", sig, f * alpha, C.BUDGET)
                    aus[f"{start}|{sig}|{schritt}|{f}"]["alpha_abgestimmt"] = num(alpha)
    return aus


def mess_lernen():
    """Tabelle: Wagen und Skalar, fest und normiert, Basislinien bei 16 000 Schritten, quadratisch auch bei 64 000."""
    aus = {}
    for name, fab in (("wagen", w.wagen), ("skalar", w.skalar)):
        st = fab()
        for budget in (C.BUDGET, C.BUDGET_LANG):
            for schritt in C.SCHRITTE:
                for basis in (("ohne", "zeit", "quad") if budget == C.BUDGET else ("quad",)):
                    for sig in C.E2_SIGMA:
                        alpha = abstimmen(st, "nah", schritt, basis, sig, budget)
                        erg = kurve(st, "nah", schritt, basis, sig, alpha, budget)
                        erg = {k: erg[k] for k in ("alpha", "median", "q90", "instabil", "unterwegs")}
                        erg["rand"] = alpha in (C.ALPHA_GITTER[schritt][0], C.ALPHA_GITTER[schritt][-1])
                        aus[f"{name}|{budget}|{schritt}|{basis}|{sig}"] = erg
    return aus


def mess_streuung():
    """Gelernte Streuung (log sigma), Wagen, Start 0,6·K*, Schrittweiten fest 0,01 bzw. normiert 0,03 (nicht abgestimmt), Start sigma = 1."""
    st = w.wagen()
    K0 = start_regel(st, "nah")
    aus = {}
    for schritt, a in (("norm", 0.03), ("fest", 0.01)):
        for a_s in (0.003, 0.03, 0.3):
            verlauf = []
            K = v.reinforce(st, K0, [C.BUDGET, C.BUDGET_LANG], np.arange(C.LAEUFE_MESSUNG), C.SEED_MESSUNG, sigma=1.0, alpha=a, T=C.T,
                            E=C.E, schritt=schritt, basis="quad", sigma_lernen=a_s, verlauf=verlauf)
            for b in (C.BUDGET, C.BUDGET_LANG):
                z = v.kennzahlen(v.kosten_verhaeltnis(st, K[b]))
                s = [s_ for n_, s_ in verlauf if n_ == b][0]
                aus[f"{schritt}|{a_s}|{b}"] = {"sigma": num(np.median(s)), "median": num(z["median"]), "q90": num(z["q90"]),
                                               "instabil": num(z["instabil"])}
    return aus


# ------------------------------------------------------------------ Stellgrenze

def grenze_zelle(k, sigma, umax, n_stapel=C.E3_STAPEL, seed=C.SEED_MESSUNG):
    """Eine Zelle von Experiment 3: exakter Gradient (Gitter), Mittel und Standardfehler der Schätzer mit gewürfelter und angelegter
    Aktion je Basislinie, Anteil abgeschnittener Aktionen."""
    st = w.skalar(u_max=umax)
    K = np.array([[k]])
    exakt = gr.grad_gitter(k, sigma, umax, C.T)
    X, U, eps, Cc = _bahnen_bloecke_seed(st, K, sigma, n_stapel, seed)
    zelle = {"exakt": num(exakt), "geklemmt_anteil": num(np.mean(np.concatenate([np.abs(u) > umax for u in U])))}
    for basis in C.E3_BASEN:
        for geklemmt, art in ((False, "gewuerfelt"), (True, "angelegt")):
            g = _schaetze_bloecke(st, K, sigma, X, U, eps, Cc, basis, geklemmt)[:, 0, 0]
            zelle[f"{basis}|{art}"] = [num(g.mean()), num(g.std(ddof=1) / np.sqrt(len(g)))]
    return zelle


def _bahnen_bloecke_seed(st, K, sigma, n_stapel, seed, block=2000):
    teile, nr, fertig = [], 0, 0
    while fertig < n_stapel:
        teile.append(sc.bahnen(st, K, sigma, C.T, C.E, min(block, n_stapel - fertig), seed, nr=nr))
        fertig += teile[-1][0].shape[0]
        nr += 1
    return tuple(list(t) for t in zip(*teile))


def mess_grenze_gradient():
    return {f"{k}|{sig}|{um}": grenze_zelle(k, sig, um) for k in C.E3_K for sig in C.E3_SIGMA for um in C.U_MAXE}


def _bewerte(st, K, laeufe=4000, T=600):
    return gr.kosten_regeln(st, K, seed=9001, laeufe=laeufe, T=T, einlauf=100)


def mess_grenze_lernen():
    """Lernläufe an der Stellgrenze, sigma = 0,5 fest; J/J* gegen die simulierte Gitterregel mit denselben Würfen."""
    aus = {}
    alpha_gitter = {"fest": tuple(10.0 ** (k / 2) for k in range(-8, 1)), "norm": tuple(10.0 ** (k / 2) for k in range(-8, 0))}
    for name, st in (("skalar", w.skalar(u_max=0.5)), ("wagen", w.wagen(u_max=0.3))):
        J0 = C.J_GRENZE[(name, st.u_max)]
        frei = w.wagen() if name == "wagen" else w.skalar()
        K_stern = w.riccati(frei)[1]
        aus[f"{name}|lqr"] = num(_bewerte(st, K_stern[None])[0] / J0)
        for schritt in C.SCHRITTE:
            for geklemmt in (False, True):
                erg = []
                for a in alpha_gitter[schritt]:
                    K = v.reinforce(st, C.START_FAKTOR * K_stern, [C.BUDGET], np.arange(C.LAEUFE_ABSTIMMUNG), C.SEED_ABSTIMMUNG, sigma=0.5,
                                    alpha=float(a), T=C.T, E=C.E, schritt=schritt, basis="quad", geklemmt=geklemmt)[C.BUDGET]
                    erg.append((float(np.median(_bewerte(st, K, laeufe=200, T=300))), a))
                alpha = float(min(erg)[1])
                K = v.reinforce(st, C.START_FAKTOR * K_stern, [C.BUDGET, C.BUDGET_LANG], np.arange(C.LAEUFE_MESSUNG), C.SEED_MESSUNG,
                                sigma=0.5, alpha=alpha, T=C.T, E=C.E, schritt=schritt, basis="quad", geklemmt=geklemmt)
                for b in (C.BUDGET, C.BUDGET_LANG):
                    vv = _bewerte(st, K[b]) / J0
                    z = v.kennzahlen(vv)
                    aus[f"{name}|{schritt}|{'angelegt' if geklemmt else 'gewuerfelt'}|{b}"] = {
                        "alpha": num(alpha), "median": num(z["median"]), "q90": num(z["q90"]),
                        "gewicht_median": [num(x) for x in np.median(K[b][:, 0, :], axis=0)]}
    return aus


def mess_optimum_grenze():
    """Warum längeres Lernen an der Grenze schlechter werden kann: Die beste Regel für die gewürfelte Politik (sigma = 0,5) ist eine andere
    als die beste Regel ohne Würfeln. Skalar, u_max 0,5: Kosten der Regel ohne Würfeln (Simulation, gemeinsame Würfe) und Horizontkosten
    mit Würfeln (Gitter) je Gewicht k."""
    st = w.skalar(u_max=0.5)
    ks = np.round(np.concatenate([np.arange(0.3, 2.001, 0.05), [2.5, 3.0, 4.0, 6.0, 10.0]]), 4)
    ohne = _bewerte(st, ks[:, None, None], laeufe=4000, T=600)
    mit = np.array([gr.j_gitter(float(k), 0.5, 0.5, C.T) for k in ks])
    ohne_horizont = np.array([gr.j_gitter(float(k), 0.0, 0.5, C.T) for k in ks])
    i_o, i_m, i_h = int(np.argmin(ohne)), int(np.argmin(mit)), int(np.argmin(ohne_horizont))
    return {"k": [num(k) for k in ks], "j_ohne": [num(x) for x in ohne], "j_mit_horizont": [num(x) for x in mit],
            "k_bester_ohne": num(ks[i_o]), "k_bester_mit": num(ks[i_m]), "k_bester_horizont_ohne": num(ks[i_h]),
            "j_ohne_beim_besten_mit": num(ohne[i_m] / ohne[i_o])}


ABSCHNITTE = {"rauschen": mess_rauschen, "mittelwert": mess_mittelwert, "schritt": mess_schritt, "e2": mess_e2, "lernen": mess_lernen,
              "streuung": mess_streuung, "grenze_gradient": mess_grenze_gradient, "grenze_lernen": mess_grenze_lernen,
              "optimum_grenze": mess_optimum_grenze}
