"""Orakel: jede Kerngröße auf einem zweiten Rechenweg.

* Horizontkosten J_T: Vorwärtsrechnung der Momente Σ_t (statt der Rückwärtsrechnung der Wertmatrizen) und Simulation mit Störung und Würfeln.
* Gradient: Differenzenquotient der Vorwärtsrechnung.
* Gradientenschätzer: eine ausgeschriebene Schleife in reinem Python (Skalarstrecke) und ein Schritt des kopierten Kerns.
* Stationäre Kosten und Stabilität vieler Regeln: Jury-Kriterium (Spur und Determinante) und Iteration der Kovarianz.
* Stellgrenze: die Score-Formel mit gewürfelter Aktion gegen den Differenzenquotienten einer Quadratur (ein Schritt) und das Gitter gegen Simulation.
* Handbeispiel: Vollaufzählung in Bruchrechnung."""

import math
from fractions import Fraction

import numpy as np
import pytest

import gap_exakt as ex
import gap_grenze as gr
import gap_hand as H
import gap_schaetzer as sc
import gap_verfahren as v
import gap_welt as w


def _j_vorwaerts(st, K, sigma, T):
    """J_T aus den Momenten: E[x_t x_t'] vorwärts, Kosten je Schritt Spur((Q + K'RK) Σ_t) + sigma² Spur(R)."""
    M = st.A - st.B @ K
    S = st.s_start ** 2 * np.eye(st.n)
    summe = 0.0
    for _ in range(T):
        summe += np.trace((st.Q + K.T @ st.R @ K) @ S) + sigma ** 2 * np.trace(st.R)
        S = M @ S @ M.T + (st.s ** 2 + sigma ** 2) * (st.B @ st.B.T)
    return summe / T


@pytest.mark.parametrize("name", ["wagen", "skalar"])
def test_horizontkosten_und_gradient_gegen_vorwaertsrechnung(name):
    st = w.wagen() if name == "wagen" else w.skalar()
    K = 0.6 * w.riccati(st)[1]
    for sig in (0.1, 0.3, 1.0):
        assert ex.j_horizont(st, K, sig, 20) == pytest.approx(_j_vorwaerts(st, K, sig, 20), rel=1e-10)
        h = 1e-5
        num = np.zeros_like(K)
        for i in range(K.shape[0]):
            for j in range(K.shape[1]):
                d = np.zeros_like(K)
                d[i, j] = h
                num[i, j] = (_j_vorwaerts(st, K + d, sig, 20) - _j_vorwaerts(st, K - d, sig, 20)) / (2 * h)
        assert ex.gradient(st, K, sig, 20) == pytest.approx(num, rel=1e-6)


def test_horizontkosten_gegen_simulation():
    st = w.wagen()
    K = 0.6 * w.riccati(st)[1]
    _, _, _, Cc = w.episode(st, K, 0.3, 20, 4242, np.arange(60_000), 0)
    assert float(Cc.mean()) == pytest.approx(ex.j_horizont(st, K, 0.3, 20), rel=0.02)


def _stapel_in_reinem_python(X, eps, C, sigma, basis):
    """Skalar: g = -1/(E T) Σ eps x (G - b) / sigma, G Restkosten, b Null oder Zeitmittel über die Episoden."""
    E, T = len(C), len(C[0])
    G = [[0.0] * T for _ in range(E)]
    for e in range(E):
        laufend = 0.0
        for t in range(T - 1, -1, -1):
            laufend += C[e][t]
            G[e][t] = laufend
    b = [0.0] * T
    if basis == "zeit":
        for t in range(T):
            b[t] = sum(G[e][t] for e in range(E)) / E
    summe = 0.0
    for e in range(E):
        for t in range(T):
            summe += eps[e][t] * X[e][t] * (G[e][t] - b[t])
    return -summe / (sigma * E * T)


@pytest.mark.parametrize("basis", ["ohne", "zeit"])
def test_schaetzer_gegen_schleife_in_reinem_python(basis):
    st = w.skalar()
    K = 0.6 * w.riccati(st)[1]
    X, U, eps, C = sc.bahnen(st, K, 0.3, 20, 4, 3, 1000)
    g = sc.schaetze(st, K, 0.3, X, U, eps, C, basis)
    for l in range(3):
        hand = _stapel_in_reinem_python(X[l, :, :, 0].tolist(), eps[l, :, :, 0].tolist(), C[l].tolist(), 0.3, basis)
        assert g[l, 0, 0] == pytest.approx(hand, rel=1e-9)


@pytest.mark.parametrize("basis,geklemmt", [("ohne", False), ("zeit", False), ("quad", False), ("quad", True)])
def test_schaetzer_gegen_einen_schritt_des_kerns(basis, geklemmt):
    st = w.wagen(u_max=0.5) if geklemmt else w.wagen()
    K = 0.6 * w.riccati(w.wagen())[1]
    a = 1e-4
    aus = v.reinforce(st, K, [80], [3], 1000, sigma=0.3, alpha=a, T=20, E=4, schritt="fest", basis=basis, geklemmt=geklemmt)[80]
    kern = (K - aus[0]) / a
    eigen = sc.stapel(st, K, 0.3, 20, 4, 1, 1000, basis, geklemmt, ids=v.welt_ids([3], 4))[0]
    assert kern == pytest.approx(eigen, rel=1e-7)


def test_quadratische_basislinie_gegen_lstsq():
    st = w.wagen()
    K = 0.6 * w.riccati(st)[1]
    X, U, eps, C = sc.bahnen(st, K, 0.3, 20, 4, 2, 7)
    G = sc.restkosten(C)
    rest = np.arange(20, 0, -1) / 20
    zeilen, ziele = [], []
    for e in range(4):
        for t in range(20):
            x1, x2 = X[0, e, t]
            phi = [x1 * x1, x1 * x2, x2 * x2]
            zeilen.append([1.0, rest[t], *phi, *[p * rest[t] for p in phi]])
            ziele.append(G[0, e, t])
    koef = np.linalg.lstsq(np.array(zeilen), np.array(ziele), rcond=None)[0]
    b_hand = (np.array(zeilen) @ koef).reshape(4, 20)
    assert sc.basislinie(st, K, 0.3, X, G, "quad")[0] == pytest.approx(b_hand, abs=2e-3)          # die Demo regularisiert mit 1e-6


def _jury_stabil(M):
    """2x2: beide Eigenwerte im Einheitskreis genau dann, wenn |det| < 1 und |spur| < 1 + det."""
    spur, det = M[0, 0] + M[1, 1], M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]
    return abs(det) < 1 and abs(spur) < 1 + det


def test_stabilitaet_vieler_regeln_gegen_das_jury_kriterium():
    st = w.wagen()
    rng = np.random.default_rng(3)
    Ks = rng.uniform(-1.0, 3.0, size=(400, 1, 2))
    erwartet = [_jury_stabil(st.A - st.B @ K) for K in Ks]
    assert list(ex.stabil_viele(st, Ks)) == erwartet
    assert any(erwartet) and not all(erwartet)


@pytest.mark.parametrize("name", ["wagen", "skalar"])
def test_kosten_vieler_regeln_gegen_iteration_der_kovarianz(name):
    st = w.wagen() if name == "wagen" else w.skalar()
    K_stern = w.riccati(st)[1]
    Ks = np.stack([f * K_stern for f in (0.6, 0.9, 1.0, 1.3, -0.5)])
    aus = ex.kosten_viele(st, Ks)
    for K, j in zip(Ks, aus):
        M = st.A - st.B @ K
        if max(abs(np.linalg.eigvals(M))) >= 1:
            assert np.isinf(j)
            continue
        S = np.zeros((st.n, st.n))
        for _ in range(3000):
            S = M @ S @ M.T + st.s ** 2 * (st.B @ st.B.T)
        assert j == pytest.approx(np.trace((st.Q + K.T @ st.R @ K) @ S), rel=1e-9)
        assert j == pytest.approx(w.kosten(st, K), rel=1e-12)
    assert np.isinf(aus[-1])


def _erwartung(f, sigma, mu):
    e = np.linspace(-10, 10, 40001)
    d = np.exp(-0.5 * e * e)
    d /= d.sum()
    return float((d * f(mu + sigma * e, e)).sum())


@pytest.mark.parametrize("mu,sigma,grenze", [(0.9, 0.3, 0.5), (-0.4, 1.0, 0.5), (0.2, 0.3, 0.25)])
def test_gewuerfelte_aktion_im_score_gibt_die_ableitung_an_der_grenze(mu, sigma, grenze):
    """Ein Schritt: d/dmu E[c(clip(mu + sigma e))] = E[c(clip(u)) e/sigma]. Mit der angelegten Aktion im Score kommt etwas anderes heraus."""
    c = lambda u: (1 + np.clip(u, -grenze, grenze)) ** 2 + np.clip(u, -grenze, grenze) ** 2
    ableitung = (_erwartung(lambda u, e: c(u), sigma, mu + 1e-4) - _erwartung(lambda u, e: c(u), sigma, mu - 1e-4)) / 2e-4
    gewuerfelt = _erwartung(lambda u, e: c(u) * e / sigma, sigma, mu)
    angelegt = _erwartung(lambda u, e: c(u) * (np.clip(u, -grenze, grenze) - mu) / sigma ** 2, sigma, mu)
    assert gewuerfelt == pytest.approx(ableitung, abs=1e-3)
    assert angelegt != pytest.approx(ableitung, abs=1e-2)


def test_gitter_ohne_wirksame_grenze_trifft_die_formel():
    st = w.skalar()
    for k, sig in ((0.6, 0.5), (1.2, 0.3)):
        assert gr.j_gitter(k, sig, 1e3, 20) == pytest.approx(ex.j_horizont(st, np.array([[k]]), sig, 20), rel=2e-3)


def test_gitter_mit_grenze_gegen_simulation():
    st = w.skalar(u_max=0.5)
    K = np.array([[0.618]])
    _, _, _, Cc = w.episode(st, K, 0.3, 20, 99, np.arange(60_000), 0)
    assert gr.j_gitter(0.618, 0.3, 0.5, 20) == pytest.approx(float(Cc.mean()), rel=0.02)


def test_kosten_vieler_regeln_an_der_grenze_gegen_den_kern():
    st = w.wagen(u_max=0.3)
    Ks = 0.6 * w.riccati(w.wagen())[1][None] * np.array([0.8, 1.0, 1.5])[:, None, None]
    aus = gr.kosten_regeln(st, Ks, seed=9001, laeufe=200, T=100, einlauf=20)
    for K, j in zip(Ks, aus):
        assert j == pytest.approx(w.kosten_simuliert(st, lambda x: w.linear(K, x), seed=9001, laeufe=200, T=100, einlauf=20), rel=1e-12)


def test_handbeispiel_in_bruchrechnung():
    assert H.kosten(H.aktion(1)) == Fraction(13, 8) and H.kosten(H.aktion(-1)) == Fraction(5, 8)
    for b, erwartet in ((Fraction(0), (Fraction(-13, 4), Fraction(5, 4))), (Fraction(9, 8), (Fraction(-1), Fraction(-1)))):
        assert (H.schaetzwert(1, b), H.schaetzwert(-1, b)) == erwartet
        assert H.mittelwert(b) == H.exakt() == -1
    g = H.schaetzwert(1, 0)
    assert H.fester_schritt(g) == Fraction(7, 2) and not H.stabil(H.fester_schritt(g))
    assert H.normierter_schritt(g) == Fraction(5, 4) and H.stabil(H.normierter_schritt(g))
    assert H.angelegt(H.aktion(-1)) == -H.GRENZE_HAND and H.aktion(-1) == Fraction(-3, 4)
    assert H.wurf_aus_angelegt(H.angelegt(H.aktion(-1))) == Fraction(-1, 2)


def test_lineare_kosten_an_der_grenze_gegen_quadratur():
    exakt, gewuerfelt, angelegt = H.lineare_kosten_an_der_grenze()
    c = lambda u, e: np.clip(u, -1, 1)
    h = 1e-4
    assert (_erwartung(c, 1.0, h) - _erwartung(c, 1.0, -h)) / (2 * h) == pytest.approx(exakt, abs=1e-3)
    assert _erwartung(lambda u, e: c(u, e) * e, 1.0, 0.0) == pytest.approx(gewuerfelt, abs=1e-5)
    assert _erwartung(lambda u, e: c(u, e) * np.clip(u, -1, 1), 1.0, 0.0) == pytest.approx(angelegt, abs=1e-5)
    assert exakt == pytest.approx(0.6827, abs=1e-4) and angelegt == pytest.approx(0.5161, abs=1e-4)
