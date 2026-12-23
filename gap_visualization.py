"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange), damit Touch-Geräte beim Scrollen nicht am Diagramm hängen bleiben."""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import gap_constants as C


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _base(fig, height=360):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.2), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


def figur_episode(mittel, aktion):
    """Eine Episode: das Mittel -Kx (Linie) und die gewürfelte Aktion (Punkte) je Schritt."""
    t = list(range(len(mittel)))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t, y=list(mittel), mode="lines", line=dict(color=C.COLOR_EXAKT, width=2), name="Mittel −Kx (Regel)"))
    fig.add_trace(go.Scatter(x=t, y=list(aktion), mode="markers", marker=dict(color=C.COLOR_MITTEL, size=9), name="gewürfelte Aktion u"))
    fig.update_xaxes(title_text="Schritt t")
    fig.update_yaxes(title_text="Beschleunigung u")
    return _base(fig, 300)


def _bereich(werte, mindestens=()):
    v = np.concatenate([np.asarray(werte, dtype=float), np.asarray(mindestens, dtype=float)])
    lo, hi = float(np.min(v)), float(np.max(v))
    rand = 0.08 * max(hi - lo, 1e-6)
    return [lo - rand, hi + rand]


def figur_wachsen(g_exakt, zeilen):
    """Die Schätzung aus 1, 4, 16 ... Episoden in der Ebene der beiden Gewichte; Stern = exakter Gradient, Kreuz = Nullpunkt."""
    fig = go.Figure()
    g = np.array([z["g"] for z in zeilen])
    fig.add_trace(go.Scatter(x=g[:, 0], y=g[:, 1], mode="lines+markers+text", line=dict(color="rgba(120,120,120,0.45)", width=1),
                             marker=dict(size=11, color=C.COLOR_MITTEL), text=[f"{z['episoden']}" for z in zeilen], textposition="top center",
                             name="Schätzung (Zahl = Episoden)"))
    fig.add_trace(go.Scatter(x=[g_exakt[0]], y=[g_exakt[1]], mode="markers", marker=dict(size=18, symbol="star", color=C.COLOR_EXAKT),
                             name="exakter Gradient"))
    fig.add_trace(go.Scatter(x=[0], y=[0], mode="markers", marker=dict(size=10, symbol="x", color="gray"), name="Nullpunkt"))
    fig.update_xaxes(title_text="∂J/∂k₁ (Ort)", range=_bereich(g[:, 0], (g_exakt[0], 0)))
    fig.update_yaxes(title_text="∂J/∂k₂ (Geschwindigkeit)", range=_bereich(g[:, 1], (g_exakt[1], 0)))
    return _base(fig, 380)


def figur_wolke(a):
    """Wolke der Gradientenschätzungen; rot: der beste Schritt am exakten Gradienten, angewandt auf diese Schätzung, kippt die Regelung.
    Rückgabe (Figur, Zahl der Punkte außerhalb des gezeigten Ausschnitts)."""
    g, gex, m = a["g"], a["g_exakt"], a["mittel"]
    lo = np.percentile(g, 1, axis=0)
    hi = np.percentile(g, 99, axis=0)
    bereich = [_bereich([lo[i], hi[i]], (gex[i], 0.0, m[i])) for i in range(2)]
    aussen = int(np.sum((g[:, 0] < bereich[0][0]) | (g[:, 0] > bereich[0][1]) | (g[:, 1] < bereich[1][0]) | (g[:, 1] > bereich[1][1])))
    fig = go.Figure()
    for maske, farbe, name in ((a["stabil"], C.COLOR_STABIL, "Schritt bleibt stabil"), (~a["stabil"], C.COLOR_KIPPT, "Schritt kippt die Regelung")):
        fig.add_trace(go.Scatter(x=np.round(g[maske, 0], 4), y=np.round(g[maske, 1], 4), mode="markers", marker=dict(size=5, color=farbe), name=name))
    for vektor, farbe, name, symbol in ((gex, C.COLOR_EXAKT, "exakter Gradient", "star"), (m, "#d99a3d", "Mittel der Schätzungen", "diamond")):
        fig.add_trace(go.Scatter(x=[0, vektor[0]], y=[0, vektor[1]], mode="lines+markers", line=dict(color=farbe, width=2),
                                 marker=dict(size=[1, 15], symbol=symbol, color=farbe), name=name))
    fig.update_xaxes(title_text="∂J/∂k₁ (Ort)", range=bereich[0])
    fig.update_yaxes(title_text="∂J/∂k₂ (Geschwindigkeit)", range=bereich[1])
    return _base(fig, 420), aussen


def figur_kurven(zeilen):
    """zeilen: {Name: (E2-Zeile, Farbe)}. Oben der Median J/J* (logarithmisch), unten der Anteil instabiler Läufe."""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.65, 0.35],
                        subplot_titles=("Median J/J* (kleiner ist besser)", "Anteil instabiler Läufe"))
    for name, (z, farbe) in zeilen.items():
        x = z["punkte"]
        med = [None if v is None else min(v, 100.0) for v in z["kurve_median"]]
        fig.add_trace(go.Scatter(x=x, y=med, mode="lines", line=dict(color=farbe, width=3), name=name), row=1, col=1)
        fig.add_trace(go.Scatter(x=x, y=[v for v in z["kurve_instabil"]], mode="lines", line=dict(color=farbe, width=2), name=name,
                                 showlegend=False), row=2, col=1)
    fig.update_yaxes(type="log", range=[-0.005, 2.02], row=1, col=1)
    fig.update_yaxes(range=[-0.03, 1.03], tickformat=".0%", row=2, col=1)
    fig.update_xaxes(title_text="Schritte in der Umgebung", row=2, col=1)
    return _base(fig, 460)


def figur_grenze(zelle, basis_namen):
    """Balken: exakter Gradient, Mittel mit gewürfelter und mit angelegter Aktion im Score (±2 Standardfehler), je Basislinie."""
    basen = list(basis_namen)
    x = [basis_namen[b] for b in basen]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=x, y=[zelle["exakt"]] * len(basen), marker_color=C.COLOR_EXAKT, name="exakt (Gitter)"))
    for art, farbe, name in (("gewuerfelt", C.COLOR_GEWUERFELT, "gewürfelte Aktion im Score"), ("angelegt", C.COLOR_ANGELEGT, "angelegte Aktion im Score")):
        fig.add_trace(go.Bar(x=x, y=[zelle[f"{b}|{art}"][0] for b in basen],
                             error_y=dict(type="data", array=[2 * zelle[f"{b}|{art}"][1] for b in basen], visible=True), marker_color=farbe, name=name))
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="Ableitung nach k")
    return _base(fig, 380)


def figur_rauschen(rel_je_basis, gewaehlt):
    """rel_je_basis: {Basis: {sigma: Rauschen}}; log-log über sigma, die gewählte Basis fett."""
    fig = go.Figure()
    for basis, werte in rel_je_basis.items():
        sig = sorted(werte)
        fig.add_trace(go.Scatter(x=sig, y=[werte[s] for s in sig], mode="lines+markers", name=C.BASIS_NAMEN[basis],
                                 line=dict(color=C.COLOR_BASEN[basis], width=4 if basis == gewaehlt else 1.5),
                                 marker=dict(size=9 if basis == gewaehlt else 6)))
    fig.update_xaxes(type="log", title_text="Streuung σ", tickvals=list(C.SIGMA_WERTE), ticktext=[f"{s:g}".replace(".", ",") for s in C.SIGMA_WERTE])
    alle = [v for w in rel_je_basis.values() for v in w.values()]
    fig.update_yaxes(type="log", title_text="relatives Rauschen", range=[np.log10(min(alle)) - 0.2, np.log10(max(alle)) + 0.2])
    fig.add_hline(y=1.0, line=dict(color="gray", width=1, dash="dot"))
    return _base(fig, 400)
