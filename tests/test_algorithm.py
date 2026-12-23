"""Kernroutinen der Demo: Zerlegung der Schätzer, Basislinien, bester Schritt, Stabilität, Rauschen, Handwerte."""

import numpy as np
import pytest

import gap_constants as C
import gap_exakt as ex
import gap_messung as M
import gap_schaetzer as sc
import gap_welt as w

WAGEN = w.wagen()
K0 = 0.6 * w.riccati(WAGEN)[1]


def test_restkosten_und_basislinien_an_kleinen_zahlen():
    Cc = np.array([[[1.0, 2.0, 3.0], [4.0, 0.0, 2.0]]])                     # L=1, E=2, T=3
    G = sc.restkosten(Cc)
    assert G.tolist() == [[[6.0, 5.0, 3.0], [6.0, 2.0, 2.0]]]
    X = np.zeros((1, 2, 3, 2))
    assert sc.basislinie(WAGEN, K0, 0.3, X, G, "ohne") == 0.0
    assert sc.basislinie(WAGEN, K0, 0.3, X, G, "zeit").tolist() == [[[6.0, 3.5, 2.5]]]
    assert sc.basislinie(WAGEN, K0, 0.3, X, G, "zeit_fremd").tolist() == [[[6.0, 2.0, 2.0], [6.0, 5.0, 3.0]]]


def test_schaetzer_von_hand_an_zwei_schritten():
    st = w.skalar()
    X = np.array([[[[2.0], [1.0]]]])                                        # L=1, E=1, T=2
    eps = np.array([[[[1.0], [-1.0]]]])
    Cc = np.array([[[3.0, 5.0]]])
    g = sc.schaetze(st, np.array([[0.5]]), 0.5, X, eps.copy(), eps, Cc, "ohne")
    # -(1/(E T)) * (eps x G / sigma): G = (8, 5); (1*2*8 + (-1)*1*5) / 0.5 = 22; 22 / 2 = 11
    assert g[0, 0, 0] == pytest.approx(-11.0)


def test_geklemmte_aktion_ersetzt_den_wurf():
    st = w.skalar(u_max=0.5)
    X = np.array([[[[1.0]]]])
    U = np.array([[[[-0.75]]]])
    eps = np.array([[[[-1.0]]]])
    Cc = np.array([[[2.0]]])
    roh = sc.schaetze(st, np.array([[0.25]]), 0.5, X, U, eps, Cc, "ohne", False)
    geklemmt = sc.schaetze(st, np.array([[0.25]]), 0.5, X, U, eps, Cc, "ohne", True)
    assert roh[0, 0, 0] == pytest.approx(-(-1.0 * 1.0 * 2.0) / 0.5)
    assert geklemmt[0, 0, 0] == pytest.approx(-(-0.5 * 1.0 * 2.0) / 0.5)


def test_viele_stapel_ist_die_aneinanderreihung_der_bloecke():
    g = sc.viele_stapel(WAGEN, K0, 0.3, 20, 4, 7, 3, "quad", block=3)
    assert g.shape == (7, 1, 2)
    assert g[:3] == pytest.approx(sc.stapel(WAGEN, K0, 0.3, 20, 4, 3, 3, "quad", nr=0))
    assert g[6] == pytest.approx(sc.stapel(WAGEN, K0, 0.3, 20, 4, 3, 3, "quad", nr=2)[0])


def test_exakte_basislinie_ist_die_wertfunktion_der_regel():
    st = WAGEN
    X = np.zeros((1, 2, 3, 2))
    X[0, 0, 0] = (1.0, 0.0)
    G = np.zeros((1, 2, 3))
    b = sc.basislinie(st, K0, 0.0, X, G, "exakt")
    P, c = ex.rueckwaerts(st, K0, 0.0, 3)
    assert b[0, 0, 0] == pytest.approx(P[0][0, 0] + c[0])


def test_relatives_rauschen_von_hand():
    g = np.array([[[2.0, 0.0]], [[0.0, 0.0]]])
    exakt = np.array([[1.0, 0.0]])
    assert sc.relatives_rauschen(g, exakt) == pytest.approx(1.0)


def test_bester_schritt_senkt_die_horizontkosten_am_meisten():
    g = ex.gradient(WAGEN, K0, 0.3, 20)
    a = ex.bester_schritt(WAGEN, K0, 0.3, 20, g)
    beste = ex.j_horizont(WAGEN, K0 - a * g, 0.3, 20)
    for f in (0.5, 0.8, 1.2, 2.0):
        K = K0 - f * a * g
        if ex.stabil_viele(WAGEN, K[None])[0]:
            assert ex.j_horizont(WAGEN, K, 0.3, 20) >= beste - 1e-9
    assert beste < ex.j_horizont(WAGEN, K0, 0.3, 20)


def test_startregel_und_json_zahlen():
    assert M.start_regel(WAGEN, "nah") == pytest.approx(K0)
    assert M.start_regel(WAGEN, "null").tolist() == [[0.0, 0.0]]
    assert M.num(float("inf")) is None and M.num(float("nan")) is None and M.num(1.23456789) == 1.23457


def test_konstanten_passen_zu_den_formeln():
    assert C.J_GRENZE[("skalar", 0.5)] == pytest.approx(0.4269) and C.J_GRENZE[("wagen", 0.3)] == pytest.approx(0.2803)
    assert C.ALPHA_GITTER["fest"][0] == pytest.approx(1e-5) and C.ALPHA_GITTER["fest"][-1] == pytest.approx(1.0)
    assert C.ALPHA_GITTER["norm"][0] == pytest.approx(1e-3) and C.ALPHA_GITTER["norm"][-1] == pytest.approx(10 ** -0.5)
