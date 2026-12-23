"""Handbeispiel: ein Schritt x' = x + u, Kosten x'² + u², Start x = 1, u = -k + sigma*eps mit zwei Würfen eps = +1 und -1.

Die Zahlen rechnet jeder nach: Zwei Würfe genügen, um Basislinie, Schrittarten und die Stellgrenze zu zeigen."""

import math
from fractions import Fraction

K_HAND = Fraction(1, 4)
SIGMA_HAND = Fraction(1, 2)
GRENZE_HAND = Fraction(1, 2)
WUERFE = (1, -1)


def kosten(u):
    return (1 + u) ** 2 + u ** 2


def aktion(eps, k=K_HAND, sigma=SIGMA_HAND):
    return -k + sigma * eps


def schaetzwert(eps, b, k=K_HAND, sigma=SIGMA_HAND):
    """g = -(Score) * (Kosten - b) mit x = 1: -eps * (c - b) / sigma."""
    return -eps * (kosten(aktion(eps, k, sigma)) - b) / sigma


def mittelwert(b):
    return sum(schaetzwert(e, b) for e in WUERFE) / len(WUERFE)


def exakt(k=K_HAND):
    """Ableitung von E[Kosten] = (1-k)² + k² + 2 sigma² nach k."""
    return 4 * k - 2


def stabil(k):
    """x' = (1 - k) x ist stabil für 0 < k < 2."""
    return 0 < k < 2


def fester_schritt(g, alpha=1, k=K_HAND):
    return k - alpha * g


def normierter_schritt(g, alpha=1, k=K_HAND):
    return k - alpha * (1 if g > 0 else -1)


def angelegt(u, grenze=GRENZE_HAND):
    return max(-grenze, min(grenze, u))


def wurf_aus_angelegt(u_angelegt, k=K_HAND, sigma=SIGMA_HAND):
    """Der Würfelwert, den die angelegte Aktion vortäuscht: (u - Mittelwert) / sigma."""
    return (u_angelegt + k) / sigma


def lineare_kosten_an_der_grenze():
    """Kosten = angelegte Aktion, Mittelwert 0, sigma = 1, Grenze 1. Rückgabe (exakte Ableitung nach dem Mittelwert, Erwartung mit
    gewürfeltem Wurf im Score, Erwartung mit angelegter Aktion im Score). Die beiden ersten sind P(|e| < 1), die dritte E[min(e², 1)]."""
    p = math.erf(1 / math.sqrt(2))
    dichte_bei_eins = math.exp(-0.5) / math.sqrt(2 * math.pi)
    angelegt_im_score = p - 2 * dichte_bei_eins + (1 - p)
    return p, p, angelegt_im_score
