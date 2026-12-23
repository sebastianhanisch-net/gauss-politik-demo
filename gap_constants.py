"""Konstanten: feste Annahmen, Regler-Werte, Presets und Farben."""

T = 20                          # Schritte je Episode
E = 4                           # Episoden je Lernschritt (ein Stapel)
START_FAKTOR = 0.6              # Startregel: 0,6-mal die beste Regel K*
SEED_MESSUNG = 1000             # Messung
SEED_ABSTIMMUNG = 500           # Abstimmung der Schrittweite
SEED_MAX, DEFAULT_SEED = 999999, SEED_MESSUNG
BUDGET, BUDGET_LANG = 16000, 64000       # Schritte in der Umgebung je Lauf
LAEUFE_ABSTIMMUNG, LAEUFE_MESSUNG = 16, 32
ALPHA_GITTER = {"fest": tuple(10.0 ** (k / 4) for k in range(-20, 1)), "norm": tuple(10.0 ** (k / 4) for k in range(-12, -1))}
KONTROLL_JE = 400               # Abstand der gezeichneten Punkte der Lernkurven (in Schritten)

# Experiment 1: wie laut ist der Gradient?
SIGMA_WERTE = (0.03, 0.1, 0.3, 1.0, 3.0)
DEFAULT_SIGMA = 0.3
BASEN = ("ohne", "zeit", "quad", "exakt")
BASIS_NAMEN = {"ohne": "keine Basislinie", "zeit": "Zeitmittel der Episoden", "quad": "quadratisch in x (angepasst)", "exakt": "exakte Werte V (nur zum Vergleich)"}
DEFAULT_BASIS = "quad"
E1_EPISODEN = (4, 10, 100)
N_STAPEL = {4: 500, 10: 500, 100: 200}       # Schätzungen je Wolke, weniger bei vielen Episoden (Rechenzeit)

# Experiment 2: fest oder normiert?
STARTS = ("nah", "null")
START_NAMEN = {"nah": "0,6 · K* (stabil)", "null": "K = 0 (nicht stabil)"}
ALPHA_FAKTOREN = (0.1, 0.3, 1.0, 3.0, 10.0)
E2_SIGMA = (0.1, 0.3, 1.0)
SCHRITTE = ("fest", "norm")
SCHRITT_NAMEN = {"fest": "fest (α · g)", "norm": "normiert (α · g/|g|)"}

# Experiment 3: Stellgrenze (nur Skalarstrecke, vorgerechnet)
U_MAXE = (0.25, 0.5, 1.0, 2.0)
E3_SIGMA = (0.3, 1.0)
E3_K = (0.618, 1.2)
E3_STAPEL = 40000
E3_BASEN = ("quad_fremd", "quad", "zeit")
E3_BASIS_NAMEN = {"quad_fremd": "quadratisch, Nachbarstapel", "quad": "quadratisch, derselbe Stapel", "zeit": "Zeitmittel, derselbe Stapel"}

# Experiment 4: wann ist sigma egal?
STOERUNGEN = (0.0, 0.05, 0.2, 0.5)
DEFAULT_STOERUNG = 0.2

# Vergleichswert J* mit Stellgrenze: simulierte Gitterregel (gap_welt.vergleichswert_grenze, Zufalls-Seed 9001, 4000 Läufe, 600 Schritte,
# Einlauf 100), vorgerechnet; `python tools/gap_erzeugen.py --check` rechnet sie neu.
J_GRENZE = {("skalar", 0.5): 0.4269, ("wagen", 0.3): 0.2803}

# Grenzen der Verdikte
ANTEIL_KIPPT_DEUTLICH = 0.05    # ab diesem Anteil kippender Einzelschritte warnt Experiment 1
RAUSCHEN_ZAEHLT = 3.0           # Verhältnis größtes/kleinstes Rauschen über sigma, ab dem sigma "zählt"
ERREICHT = 0.02                 # J/J* - 1: bis hierher gilt ein Lernlauf als angekommen
GEKLEMMT_KAUM = 0.01            # Anteil abgeschnittener Aktionen, unter dem die Grenze "kaum greift"

COLOR_EXAKT = "#1f2a44"
COLOR_MITTEL = "#c0564b"
COLOR_STABIL = "rgba(47,107,101,0.45)"
COLOR_KIPPT = "rgba(192,86,75,0.75)"
COLOR_FEST = "#c0564b"
COLOR_NORM = "#2F6B65"
COLOR_GEWUERFELT = "#2F6B65"
COLOR_ANGELEGT = "#c0564b"
COLOR_BASEN = {"ohne": "#c0564b", "zeit": "#d99a3d", "quad": "#2F6B65", "exakt": "#4c78a8"}

PRESETS = {
    "Am Wagen (Voreinstellung)": {},
    "Ohne Basislinie": {"basis": "ohne", "basis4": "ohne"},
    "Zehnfache Schrittweite": {"faktor": 10.0},
    "Ohne Störung": {"stoer": 0.0},
    "Enge Stellgrenze": {"um": 0.25},
    "Start bei K = 0": {"start": "null"},
}
PRESET_HELP = {
    "Am Wagen (Voreinstellung)": "Wagen, σ = 0,3, quadratische Basislinie, 4 Episoden, auf Zufalls-Seed 500 abgestimmte Schrittweiten.",
    "Ohne Basislinie": "Dieselben Messungen ohne Basislinie in Experiment 1 und 4: Das Rauschen ist viel größer.",
    "Zehnfache Schrittweite": "Beide Schrittarten mit der zehnfachen abgestimmten Schrittweite (Experiment 2).",
    "Ohne Störung": "Keine Störung an der Strecke (Experiment 4): Mit quadratischer Basislinie spielt σ für das relative Rauschen kaum noch eine Rolle.",
    "Enge Stellgrenze": "Skalarstrecke, |u| ≤ 0,25 (Experiment 3): Welche Aktion gehört in den Score?",
    "Start bei K = 0": "Der Wagen startet ohne Regelung (Experiment 2): der Start ist nicht stabil.",
}
