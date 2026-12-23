"""Gradientenschätzer von REINFORCE für viele Stapel zugleich, mit denselben Formeln wie `gap_verfahren.reinforce`.

Basislinien: 'ohne'; 'zeit' (Mittel der Episoden des Stapels je Zeitpunkt); 'quad' (quadratisch in x, an denselben Stapel angepasst);
'exakt' (V_t aus gap_exakt, nur ohne Stellgrenze). Zum Vergleich zwei Fassungen, die den Stapel selbst nicht kennen: 'zeit_fremd' (Mittel
der anderen Episoden) und 'quad_fremd' (Koeffizienten aus dem Nachbarstapel)."""

import numpy as np

import gap_exakt as ex
import gap_verfahren as v
import gap_welt as w

BASEN = ("ohne", "zeit", "quad", "exakt", "zeit_fremd", "quad_fremd")


def bahnen(st, K, sigma, T, E, L, seed, nr=0, ids=None):
    """L Stapel zu je E Episoden. Rückgabe (X (L,E,T,n), U (L,E,T,m) ungeklemmt, eps (L,E,T,m), C (L,E,T)). Lauf-Nummern der Episoden
    `ids` (Vorgabe 0..L*E-1, unter 65536), Episode nr; K (m, n) für alle oder (L, m, n) je Stapel."""
    m, n = st.m, st.n
    ids = np.arange(L * E) if ids is None else ids
    Kb = np.broadcast_to(K, (L * E,) + K.shape) if K.ndim == 2 else np.repeat(K, E, axis=0)
    X, U, Eps, C = w.episode(st, Kb, sigma, T, seed, ids, nr)
    X = np.nan_to_num(np.clip(X, -1e6, 1e6))[:, :T].reshape(L, E, T, n)
    C = np.nan_to_num(np.minimum(C, 1e12), nan=1e12).reshape(L, E, T)
    return X, U.reshape(L, E, T, m), Eps.reshape(L, E, T, m), C


def restkosten(C):
    return np.cumsum(C[:, :, ::-1], axis=2)[:, :, ::-1]


def basislinie(st, K, sigma, X, G, basis):
    """Basislinie (L, E, T) bzw. 0 für 'ohne'."""
    L, E, T = G.shape
    if basis == "ohne":
        return 0.0
    if basis == "zeit":
        return G.mean(axis=1, keepdims=True)
    if basis == "zeit_fremd":
        return (G.sum(axis=1, keepdims=True) - G) / (E - 1)
    if basis in ("quad", "quad_fremd"):
        rest = np.arange(T, 0, -1, dtype=np.float64)
        anteil = np.broadcast_to(rest[None, None, :, None] / T, (L, E, T, 1))
        F = np.concatenate([np.ones((L, E, T, 1)), anteil, v._quad(X), v._quad(X) * anteil], axis=3).reshape(L, E * T, -1)
        sk = np.sqrt((F ** 2).mean(axis=1)) + 1e-12
        Fs = F / sk[:, None, :]
        M = Fs.transpose(0, 2, 1) @ Fs + 1e-6 * E * T * np.eye(F.shape[2])
        koef = np.linalg.solve(M, Fs.transpose(0, 2, 1) @ G.reshape(L, E * T, 1))
        if basis == "quad":
            return (Fs @ koef).reshape(L, E, T)
        roh = np.roll(koef / sk[:, :, None], 1, axis=0)
        return (F @ roh).reshape(L, E, T)
    assert basis == "exakt" and st.u_max is None
    P, c = ex.rueckwaerts(st, K, sigma, T)
    return np.stack([np.einsum("lei,ij,lej->le", X[:, :, t], P[t], X[:, :, t]) + c[t] for t in range(T)], axis=2)


def schaetze(st, K, sigma, X, U, eps, C, basis, geklemmt=False):
    """g (L, m, n): Mittel über die E*T Paare eines Stapels von Score mal (Restkosten - Basislinie). geklemmt: die angelegte statt der
    gewürfelten Aktion im Score."""
    L, E, T, m = eps.shape
    if geklemmt:
        mittel = U - sigma * eps
        eps = (w.klemme(st, U) - mittel) / sigma
    G = restkosten(C)
    A = G - basislinie(st, K, sigma, X, G, basis)
    return -np.einsum("letm,letn,let->lmn", eps, X, A) / sigma / (E * T)


def stapel(st, K, sigma, T, E, L, seed, basis="quad", geklemmt=False, nr=0, ids=None):
    X, U, eps, C = bahnen(st, K, sigma, T, E, L, seed, nr, ids)
    return schaetze(st, K, sigma, X, U, eps, C, basis, geklemmt)


def viele_stapel(st, K, sigma, T, E, n_stapel, seed, basis, geklemmt=False, block=2000):
    """n_stapel Gradientenschätzungen aus je E Episoden, in Blöcken gerechnet. Der letzte Block wird nur so groß wie nötig (die Würfe hängen
    an Stapelnummer und Block, nicht an der Blockgröße); nur die Nachbarstapel-Basislinie braucht immer volle Blöcke."""
    block = min(block, 65536 // E)
    teile, nr, fertig = [], 0, 0
    while fertig < n_stapel:
        L = block if basis == "quad_fremd" else min(block, n_stapel - fertig)
        teile.append(stapel(st, K, sigma, T, E, L, seed, basis, geklemmt, nr=nr))
        fertig += L
        nr += 1
    return np.concatenate(teile)[:n_stapel]


def relatives_rauschen(g, g_exakt):
    """E|g - g_exakt|² / |g_exakt|² über die Stapel."""
    return float(((g - g_exakt) ** 2).sum(axis=(1, 2)).mean() / (g_exakt ** 2).sum())
