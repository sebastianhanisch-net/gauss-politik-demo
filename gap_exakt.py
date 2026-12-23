"""Exakte Größen der Gauß-Politik auf endlichem Horizont T.

J_T(K) = (1/T) E[Summe der Kosten von T Schritten] mit u = -Kx + sigma*eps und Start N(0, s_start² I). Das ist genau das, dessen Gradient
REINFORCE mit Restkosten schätzt (nicht der stationäre Mittelwert J). Ohne Stellgrenze. Dazu schnelle Rechnungen für viele Regeln zugleich
(Stabilität und stationäre Kosten J)."""

import numpy as np

import gap_welt as w


def vorwaerts(st, K, sigma, T):
    """Σ_t = E[x_t x_t'] für t = 0..T-1."""
    M = st.A - st.B @ K
    W = (st.s ** 2 + sigma ** 2) * (st.B @ st.B.T)
    S = [st.s_start ** 2 * np.eye(st.n)]
    for _ in range(T - 1):
        S.append(M @ S[-1] @ M.T + W)
    return S


def rueckwaerts(st, K, sigma, T):
    """(P_t, c_t) mit V_t(x) = x'P_t x + c_t (Restkosten ab t), t = 0..T."""
    M = st.A - st.B @ K
    Qk = st.Q + K.T @ st.R @ K
    P, c = [np.zeros((st.n, st.n))] * (T + 1), [0.0] * (T + 1)
    P = list(P)
    for t in range(T - 1, -1, -1):
        BPB = st.B.T @ P[t + 1] @ st.B
        P[t] = Qk + M.T @ P[t + 1] @ M
        c[t] = c[t + 1] + sigma ** 2 * np.trace(st.R + BPB) + st.s ** 2 * np.trace(BPB)
    return P, c


def j_horizont(st, K, sigma, T):
    P, c = rueckwaerts(st, K, sigma, T)
    return float((st.s_start ** 2 * np.trace(P[0]) + c[0]) / T)


def gradient(st, K, sigma, T):
    """dJ_T/dK (m, n)."""
    S = vorwaerts(st, K, sigma, T)
    P, _ = rueckwaerts(st, K, sigma, T)
    g = np.zeros_like(K)
    for t in range(T):
        g = g + 2.0 * ((st.R + st.B.T @ P[t + 1] @ st.B) @ K - st.B.T @ P[t + 1] @ st.A) @ S[t]
    return g / T


def stabil_viele(st, Ks):
    """Bool-Feld: ist A - BK für jede Regel Ks[i] stabil (Spektralradius unter 1)?"""
    M = st.A[None] - st.B[None] @ Ks
    if st.n == 1:
        return np.abs(M[:, 0, 0]) < 1.0 - 1e-9
    return np.max(np.abs(np.linalg.eigvals(M)), axis=1) < 1.0 - 1e-9


def kosten_viele(st, Ks):
    """Stationäre Kosten J(K) je Regel wie `gap_welt.kosten`, in einem Zug; inf bei instabiler Regel."""
    Ks = np.asarray(Ks, dtype=np.float64)
    aus = np.full(len(Ks), np.inf)
    ok = stabil_viele(st, Ks) & np.all(np.isfinite(Ks), axis=(1, 2))
    if not ok.any():
        return aus
    K = Ks[ok]
    n = st.n
    M = st.A[None] - st.B[None] @ K
    kron = np.einsum("lij,lkm->likjm", M, M).reshape(len(K), n * n, n * n)
    W = st.s ** 2 * (st.B @ st.B.T)
    S = np.linalg.solve(np.eye(n * n)[None] - kron, np.broadcast_to(W.reshape(-1), (len(K), n * n))[..., None])[..., 0]
    S = S.reshape(len(K), n, n)
    S = (S + S.transpose(0, 2, 1)) / 2.0
    Qk = st.Q[None] + K.transpose(0, 2, 1) @ st.R[None] @ K
    aus[ok] = np.einsum("lij,lji->l", Qk, S)
    return aus


def verhaeltnis_viele(st, Ks):
    """J(K)/J* je Regel (inf bei instabiler Regel)."""
    return kosten_viele(st, Ks) / w.kosten_optimal(st)


def bester_schritt(st, K, sigma, T, gex, gitter=None):
    """Die Schrittweite alpha, mit der K - alpha*gex (gex = exakter Gradient) die Horizontkosten am stärksten senkt."""
    gitter = 10.0 ** np.arange(-4, 1.01, 0.02) if gitter is None else gitter
    Ks = K[None] - gitter[:, None, None] * gex[None]
    ok = stabil_viele(st, Ks)
    werte = [j_horizont(st, Ks[i], sigma, T) if ok[i] else np.inf for i in range(len(gitter))]
    return float(gitter[int(np.argmin(werte))])
