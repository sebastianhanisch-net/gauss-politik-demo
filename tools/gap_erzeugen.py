"""Erzeugt `gap_daten.json` (vorgerechnete Messreihen) bzw. prüft sie.

    python tools/gap_erzeugen.py                     # alle Abschnitte rechnen und schreiben
    python tools/gap_erzeugen.py --nur schritt e2    # nur diese Abschnitte
    python tools/gap_erzeugen.py --check             # alles neu rechnen und mit der Datei vergleichen (mit Toleranz)
    python tools/gap_erzeugen.py --check --nur streuung

Ein Rechenprozess, ein BLAS-Thread. Die Vergleichswerte J* der Stellgrenze (gap_constants.J_GRENZE) werden bei --check mitgeprüft."""

import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

WURZEL = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WURZEL))

import gap_constants as C  # noqa: E402
import gap_messung as M  # noqa: E402
import gap_welt as w  # noqa: E402

DATEI = WURZEL / "gap_daten.json"


def vergleiche(neu, alt, pfad, fehler, rel=0.03, absolut=0.01):
    """Zahlen mit Toleranz (BLAS-Rundung), Struktur exakt."""
    if isinstance(alt, dict):
        if not isinstance(neu, dict) or set(neu) != set(alt):
            fehler.append(f"{pfad}: andere Schlüssel")
            return
        for k in alt:
            vergleiche(neu[k], alt[k], f"{pfad}/{k}", fehler)
    elif isinstance(alt, list):
        if not isinstance(neu, list) or len(neu) != len(alt):
            fehler.append(f"{pfad}: andere Länge")
            return
        for i, (a, b) in enumerate(zip(neu, alt)):
            vergleiche(a, b, f"{pfad}[{i}]", fehler)
    elif isinstance(alt, float):
        if not isinstance(neu, (int, float)) or not math.isclose(neu, alt, rel_tol=rel, abs_tol=absolut):
            fehler.append(f"{pfad}: {neu} statt {alt}")
    elif neu != alt:
        fehler.append(f"{pfad}: {neu!r} statt {alt!r}")


def main(argv):
    pruefen = "--check" in argv
    namen = [a for a in argv if not a.startswith("--")] or list(M.ABSCHNITTE)
    daten = json.loads(DATEI.read_text(encoding="utf-8")) if DATEI.exists() else {}
    fehler = []
    for name in namen:
        t = time.perf_counter()
        neu = json.loads(json.dumps(M.ABSCHNITTE[name]()))
        print(f"{name}: {time.perf_counter() - t:.0f} s", flush=True)
        if pruefen:
            vergleiche(neu, daten.get(name), name, fehler)
        else:
            daten = json.loads(DATEI.read_text(encoding="utf-8")) if DATEI.exists() else {}
            daten[name] = neu
            DATEI.write_text(json.dumps(daten, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")
    if pruefen and ("grenze_lernen" in namen):
        for (strecke, um), wert in C.J_GRENZE.items():
            st = (w.skalar if strecke == "skalar" else w.wagen)(u_max=um)
            jetzt = w.vergleichswert_grenze(st)
            print(f"J* {strecke} u_max={um}: {jetzt:.4f} (Konstante {wert})")
            if not math.isclose(jetzt, wert, rel_tol=0.005):
                fehler.append(f"J_GRENZE {strecke} {um}: {jetzt}")
    for f in fehler[:40]:
        print("FEHLER", f)
    print(f"GESAMT: {len(fehler)} Abweichungen")
    return 1 if fehler else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
