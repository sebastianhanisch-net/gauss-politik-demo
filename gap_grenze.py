"""Stellgrenze |u| <= u_max: exakter Gradient der Skalarstrecke auf einem Gitter und gemeinsame Bewertung vieler Regeln mit denselben Würfen.

Der Gradient gilt für die gewürfelte Politik u = -kx + sigma*eps, deren Aktion die Strecke an der Grenze abschneidet; die Kosten zählen
die angelegte Aktion."""

import numpy as np

import gap_welt as w

X = np.linspace(-12.0, 12.0, 961)
_NE = 1601
EPS = -8.0 + 16.0 * (np.arange(_NE) + 0.5) / _NE
PEPS = np.exp(-0.5 * EPS * EPS)
PEPS /= PEPS.sum()


def j_gitter(k, sigma, umax, T, s=0.5):
    """J_T der Skalarstrecke mit Stellgrenze: Rückwärtsrechnung auf dem Zustandsgitter."""
    Y = X[None, :] - X[:, None]
    G = np.exp(-0.5 * (Y / s) ** 2)
    G /= G.sum(axis=1, keepdims=True)          # W[y] = E V(y + s w)
    u = np.clip(-k * X[:, None] + sigma * EPS[None, :], -umax, umax)
    c = X[:, None] ** 2 + u ** 2
    pos = (np.clip(X[:, None] + u, X[0], X[-1]) - X[0]) / (X[1] - X[0])
    i = np.minimum(pos.astype(np.int64), len(X) - 2)
    f = pos - i
    V = np.zeros(len(X))
    for _ in range(T):
        W = G @ V
        V = (c + W[i] * (1 - f) + W[i + 1] * f) @ PEPS
    rho = np.exp(-0.5 * X * X)
    rho /= rho.sum()
    return float(rho @ V) / T


def grad_gitter(k, sigma, umax, T, h=1e-3):
    return (j_gitter(k + h, sigma, umax, T) - j_gitter(k - h, sigma, umax, T)) / (2 * h)


def anteil_geklemmt(st, K, sigma, T, seed, laeufe, nr=0):
    """Anteil der gewürfelten Aktionen, die an der Grenze abgeschnitten werden."""
    U = w.episode(st, K, sigma, T, seed, np.arange(laeufe), nr)[1]
    return float(np.mean(np.abs(U) > st.u_max))


def kosten_regeln(st, Ks, seed=9001, laeufe=4000, T=600, einlauf=100, block=1_000_000):
    """Wie `gap_welt.kosten_simuliert` für u = -Kx, aber für viele Regeln Ks (R, m, n) zugleich mit denselben Würfen."""
    Ks = np.asarray(Ks, dtype=np.float64)
    R = len(Ks)
    je_block = max(1, block // laeufe)
    aus = np.empty(R)
    lauf = np.arange(laeufe)
    for a in range(0, R, je_block):
        K = Ks[a:a + je_block]
        r = len(K)
        Kb = np.repeat(K, laeufe, axis=0)
        x = np.tile(w.start(st, seed, lauf, 0), (r, 1))
        summe = np.zeros(r * laeufe)
        with np.errstate(over="ignore", invalid="ignore"):
            for t in range(T):
                z = np.uint64(t) * np.uint64(st.m)
                noise = np.stack([w.rng.normal(seed, w.rng.STROM_STOERUNG, lauf, z + np.uint64(j)) for j in range(st.m)], axis=1)
                x, c = w.uebergang(st, x, w.linear(Kb, x), np.tile(noise, (r, 1)))
                if t >= einlauf:
                    summe = summe + c
        aus[a:a + r] = summe.reshape(r, laeufe).mean(axis=1) / (T - einlauf)
    return aus
