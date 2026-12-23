"""Lesen der vorgerechneten Messreihen (`gap_daten.json`, Erzeuger `tools/gap_erzeugen.py`). Instabile Werte stehen als null."""

import json
from functools import lru_cache
from pathlib import Path

DATEI = Path(__file__).resolve().parent / "gap_daten.json"


@lru_cache(maxsize=1)
def laden() -> dict:
    return json.loads(DATEI.read_text(encoding="utf-8"))


def abschnitt(name: str) -> dict:
    return laden()[name]


def inf(x) -> float:
    """null aus der Datei ist ein instabiler (unendlicher) Wert."""
    return float("inf") if x is None else float(x)


def schritt(strecke: str, f0: float, sigma: float, episoden: int, seed="1000") -> dict:
    return abschnitt("schritt")[f"{strecke}|{f0}|{sigma}|{episoden}|{seed}"]


def e2_zeile(start: str, sigma: float, schritt_art: str, faktor: float) -> dict:
    return abschnitt("e2")[f"{start}|{sigma}|{schritt_art}|{faktor}"]


def lernen(strecke: str, budget: int, schritt_art: str, basis: str, sigma: float) -> dict:
    return abschnitt("lernen")[f"{strecke}|{budget}|{schritt_art}|{basis}|{sigma}"]


def rauschen(stoerung: float, basis: str) -> dict:
    """{sigma (float): relatives Rauschen}."""
    return {float(k): inf(x) for k, x in abschnitt("rauschen")[f"{stoerung}|{basis}"].items()}


def grenze_gradient(k: float, sigma: float, umax: float) -> dict:
    return abschnitt("grenze_gradient")[f"{k}|{sigma}|{umax}"]
