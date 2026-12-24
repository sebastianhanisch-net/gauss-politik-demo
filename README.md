# Die Zahl direkt lernen – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-gauss-politik-demo.streamlit.app/)**

Diese Demo gehört zur Konzeptreihe „Stetige Aktionen“. Die Reihe fragt, was sich ändert, wenn die Aktion eine Zahl ist. Eine lineare Regel
u = −Kx wird aus Schritten in der Umgebung gelernt und gegen die ausrechenbar beste Regel gemessen. Der Vorgänger in der Reihe zerlegt die Zahl in Stufen; diese Demo lernt die Zahl direkt: Sie würfelt um die Regel und schiebt die Gewichte zu den günstigen Würfen
(Gauß-Politik, REINFORCE). Die Folgedemos der Reihe ändern die Schrittrichtung, ersetzen das Würfeln durch einen Kritiker oder verzichten ganz auf die Richtung.

## Warum dieses Problem

Eine Beschleunigung, eine Bestellmenge oder eine Ventilstellung ist eine Zahl, keine Auswahl aus wenigen Knöpfen. Man kann diese Zahl lernen, ohne das System zu kennen: Man würfelt um die Regel und merkt sich, was danach günstig war. Offen ist, wie verlässlich
ein **einzelner Schritt** aus wenigen Versuchen ist.

## Kernfrage

Man kann die Zahl direkt lernen: um −Kx würfeln und die Gewichte zu den günstigen Würfen schieben. Eine Basislinie senkt das Rauschen dieser Richtung stark. Am Wagen kippt aus 4 Episoden der Schritt, der mit dem exakten Gradienten der beste wäre, in jedem
vierten bis zweiten Fall die Regelung (Start 0,6·K*, σ = 0,1, 0,3 und 1, quadratische Basislinie aus demselben Stapel, 4 000 Stapel je σ, Zufalls-Seed 1000).

## Modell

* **Wagen:** Zustand x = (Ort, Geschwindigkeit), Aktion u = Beschleunigung, x′ = A x + B (u + w) mit A = [[1, 1], [0, 1]], B = [0; 1] (Takt 1), Störung w ~ N(0, 0,2²), Kosten x₁² + x₂² + u² je Schritt.
* **Skalarstrecke:** x′ = x + u + w mit w ~ N(0, 0,5²), Kosten x² + u²; die beste Regel ist u = −0,618 x.
* **Politik:** u = −Kx + σε mit ε ~ N(0, 1). Je Schritt werden 4 Episoden zu 20 Schritten gespielt (80 Schritte in der Umgebung).
* **Startregel:** 0,6·K* (stabil); der Start K = 0 (nicht stabil) wird eigens genannt.
* **Maß:** J/J* = mittlere Kosten je Schritt der gelernten Regel ohne Würfeln, geteilt durch die der besten Regel K*. Ein instabiler Lauf heißt „instabil“ und geht nicht in ein Mittel ein.
* **Zufall:** SplitMix64, „Zufalls-Seed“. Schrittweiten werden auf Zufalls-Seed 500 abgestimmt, gemessen wird auf Zufalls-Seed 1000.

Die Formeln stehen im 📐-Expander der App.

## Methodik

| Baustein | Inhalt |
|---|---|
| Gradientenschätzer | Restkosten je Schritt (Kosten ab diesem Schritt), Score ε·x/σ, Basislinie: keine, Zeitmittel, quadratisch in x und linear in der Restzeit (aus demselben oder einem Nachbarstapel), exakte Wertfunktion (nur zum Vergleich) |
| Schrittarten | fest K − α·g oder normiert K − α·g/\|g\| |
| Exakte Vergleichsgrößen | Kosten über 20 Schritte und ihr Gradient aus der Rückwärtsrechnung; stationäre Kosten aus der Lyapunow-Gleichung; J* aus der Riccati-Gleichung |
| Stellgrenze | \|u\| ≤ u_max, Kosten zählen die angelegte Aktion; J* dort ist die simulierte Gitterregel auf denselben Würfen (Skalar, u_max 0,5: 0,4269; Wagen, u_max 0,3: 0,2803) |

Die Messreihen liegen vorgerechnet in `gap_daten.json` (`tools/gap_erzeugen.py`, mit `--check`); die Wolke in Experiment 1 und das Beispiel rechnen live.

**Zum Namen:** „REINFORCE“ steht hier für ein Verfahren in Anlehnung an Williams (1992, Machine Learning 8, 229–256, Abschnitte 4 bis 6), nicht für dessen Verfahren unverändert: Die Demo verrechnet je Schritt die Restkosten der Episode (in der Arbeit: eine Bewertung am Episodenende, den Fall je Schritt deutet sie nur an) und schätzt die Basislinien „Zeitmittel“ und „quadratisch“ (außer der Fassung mit Nachbarstapel) aus demselben Stapel (dort darf die Basislinie nicht von den Ausgaben der Politik abhängen). Auch der normierte Schritt geht über ihre Form hinaus (dort hängt die Schrittweite höchstens von den Gewichten und der Zeit ab). Die Sätze der Arbeit nimmt die Demo deshalb nicht in Anspruch.

## Befunde (gemessen, keine Behauptungen)

Die Messzahlen stehen in `gap_daten.json` (J* der Stellgrenze in `gap_constants.py`) und werden von `tests/test_claims.py` geprüft.

| Frage | Befund |
|---|---|
| Wie oft kippt ein voller Schritt am Wagen aus 4 Episoden (α bestimmt am exakten Gradienten, Start 0,6·K*, Basislinie aus demselben Stapel)? | 46 % bei σ = 0,1, 28 % bei σ = 0,3, 25 % bei σ = 1; mit einer Basislinie aus dem Nachbarstapel 70 %, 48 % und 36 % |
| Hilft ein kürzerer Schritt? (ebenda, σ = 0,3) | Mit α/4 kippen 2 %, mit α/10 keiner von 4 000; der Median von J/J* nach dem vollen Schritt ist 1,70 und damit schlechter als der Start (1,44) |
| Hilft mehr Daten? (ebenda, σ = 0,3) | Aus 100 Episoden je Schritt kippen 0,25 % |
| Gilt das an der Skalarstrecke? (Start 0,6·K*) | Weniger: 20 % bei σ = 0,1, 1,7 % bei σ = 0,3, 0,2 % bei σ = 1 |
| Wie laut ist die Richtung? (Wagen, Störung 0,2, Start 0,6·K*, σ = 0,3, 4 Episoden; mittlerer quadrierter Fehler in Einheiten von \|g*\|²) | keine Basislinie 45, Zeitmittel 8,3, quadratisch 1,6, exakte Werte 3,1 |
| Wann zählt σ? (quadratische Basislinie) | Ohne Störung schwankt das Rauschen über σ = 0,03 bis 3 nur um das 1,9-Fache; mit Störung 0,2 ist es bei σ = 0,03 das 19-Fache von dem bei σ = 3 |
| Was tut die Basislinie mit dem Mittel der Schätzung? (Wagen, σ = 0,3, 40 000 Stapel) | Aus demselben Stapel ist es 0,61- bzw. 0,67-mal so groß wie der exakte Gradient je Gewicht, aus dem Nachbarstapel 0,97- bzw. 0,99-mal; die Richtung stimmt in beiden Fällen (Kosinus über 0,999) |
| Fest oder normiert bei abgestimmter Schrittweite? (Wagen, σ = 0,3, 16 000 Schritte, 32 Läufe, Start 0,6·K* mit J/J* = 1,44) | Median 1,004 fest und 1,007 normiert, kein Lauf unterwegs instabil |
| Was bringt die Basislinie beim Lernen? (Wagen, σ = 0,3, 16 000 Schritte, Median J/J* fest / normiert, Schrittweite je Basislinie abgestimmt) | ohne 1,031 / 1,053, Zeitmittel 1,010 / 1,013, quadratisch 1,004 / 1,007; ohne Basislinie bleiben 12 % der Läufe instabil (fester Schritt, 4 von 32; mit den Zufalls-Seeds 2000 bis 4000 und derselben Schrittweite 9 bis 16 %) |
| Zehnfache Schrittweite (ebenda)? | fest werden alle 32 Läufe instabil, normiert ist am Ende keiner instabil (Median 1,07); mit den Zufalls-Seeds 2000 bis 4000 werden fest 31 oder 32 Läufe instabil, normiert unterwegs 6 bis 25 % |
| Start bei K = 0 (nicht stabil), σ = 0,3? | fest bleiben 25 % der Läufe instabil (Median 7,8; mit den Zufalls-Seeds 2000 bis 4000 sind es 16 %), normiert keiner (Median 1,009) |

### Stellgrenze (Skalarstrecke, |u| ≤ u_max, Mittel aus 40 000 Schätzungen, Zufalls-Seed 1000)

Bei Stellgrenze wird die Aktion abgeschnitten. Für den Score kann man die **gewürfelte** Aktion (vor dem Abschneiden) oder die **angelegte** nehmen.

| Fall (k = 0,618, σ = 0,3) | exakt | quadratische Basislinie aus dem Nachbarstapel: gewürfelt / angelegt | aus demselben Stapel: gewürfelt / angelegt |
|---|---|---|---|
| u_max = 0,5 (35 % der Aktionen abgeschnitten) | −0,273 | −0,273 / −2,249 | −0,229 / −0,146 |
| u_max = 0,25 (68 %) | −0,331 | −0,324 / −27,332 | −0,290 / +0,148 |
| u_max = 1 (5 %) | −0,069 | −0,069 / −0,208 | −0,060 / −0,060 |

In der Tabelle (σ = 0,3) macht die angelegte Aktion im Score mit der Basislinie aus dem Nachbarstapel den Wert stark falsch. Mit der Basislinie aus demselben Stapel ist davon bei u_max = 1 wenig übrig, bei u_max = 0,25 wechselt dort sogar das Vorzeichen. Wie viel übrig bleibt, hängt also von Grenze, σ und
Basislinie ab. Ein Handbeispiel zeigt die Verzerrung: Bei linearen Kosten (die angelegte Aktion), μ = 0, σ = 1, u_max = 1 ist die Ableitung 0,683, mit der angelegten Aktion im Score kommt 0,516 heraus.

### Lernläufe an der Stellgrenze (σ = 0,5, Schrittweiten auf Zufalls-Seed 500 abgestimmt, 32 Läufe)

| J/J* (Median) | Schritt | im Score | 16 000 Schritte | 64 000 Schritte |
|---|---|---|---|---|
| Skalar, u_max 0,5 | fest | gewürfelt | 1,006 | 1,076 |
| Skalar, u_max 0,5 | fest | angelegt | 1,000 | 1,041 |
| Skalar, u_max 0,5 | normiert | gewürfelt | 1,004 | 1,097 |
| Skalar, u_max 0,5 | normiert | angelegt | 1,014 | 1,159 |
| Wagen, u_max 0,3 | fest | gewürfelt | 1,139 | 1,051 |
| Wagen, u_max 0,3 | fest | angelegt | 1,023 | 1,088 |
| Wagen, u_max 0,3 | normiert | gewürfelt | 1,014 | 1,143 |
| Wagen, u_max 0,3 | normiert | angelegt | 1,029 | 1,097 |

Zum Vergleich: die bloß abgeschnittene beste Regel ohne Grenze (LQR) liegt bei 1,001 (Skalar) und 1,049 (Wagen). Die Schrittweite ist je Zeile bei 16 000 Schritten abgestimmt und bei 64 000 dieselbe. In 4 der 8 Vergleiche hat die angelegte Aktion den kleineren Median.

**Ein Grund, warum längeres Lernen bei gewürfelter Aktion schlechter sein kann** (Skalar, u_max 0,5, σ = 0,5): Gelernt wird die gewürfelte Regel. Ihre Kosten über 20 Schritte sind auf dem Gitter der Gewichte bei k = 2,5 am kleinsten, die Kosten ohne Würfeln bei k = 0,65. Mit k = 2,5 kostet die Regel ohne Würfeln das 1,282-Fache ihres besten Werts. Die Zeilen mit angelegter Aktion erklärt das nicht.

## Ehrliche Grenzen

* Die Messungen gelten für eine lineare Strecke (mit oder ohne Stellgrenze), quadratische Kosten und eine lineare Regel. Über neuronale Netze sagt die Demo nichts; DDPG, TD3 und SAC kommen nicht vor.
* J* ist mit dem bekannten Modell ausgerechnet. Am echten Gerät gibt es diesen Maßstab nicht.
* Gezählt sind Schritte in der Umgebung je Lauf, nicht die Kosten, die beim Lernen durch das Würfeln entstehen.
* Die Zahlen zum Kippen beziehen sich auf den Schritt, der mit dem exakten Gradienten der beste wäre. Auf der geschätzten Richtung ist diese Schrittweite nicht die im Mittel beste.
* Die Schrittweiten der Lernläufe sind abgestimmt; eine andere Wahl ändert die Ergebnisse, wie Experiment 2 mit dem Vielfachen zeigt.
* Gemessen sind nur ein Gewicht (Skalar) und zwei Gewichte (Wagen); über viele Gewichte ist nichts gemessen.

## Befunde und Korrekturen

* Am Wagen ist es nicht „der im Mittel beste Schritt“, der die Regelung kippt, sondern der Schritt, der mit dem exakten Gradienten der beste wäre. Auf der aus 4 Episoden geschätzten Richtung verschlechtert dieser Schritt den Median von J/J*.
* Die Lernkurven des Experiments 2 sind vorgerechnet statt live, damit ein Reglerwechsel nicht auf Lernläufe wartet. Die Schrittweite wird dort als Vielfaches der abgestimmten eingestellt.
* „Mit der quadratischen Basislinie aus demselben Stapel bleibt vom Fehler der angelegten Aktion wenig übrig“ gilt nur für schwach wirkende Grenzen. Bei u_max = 0,25 ist auch dort das Vorzeichen falsch (Tabelle oben).
* Die Lernläufe an der Stellgrenze zeigen nicht, dass die angelegte Aktion im Score das Lernen verdirbt: In mehreren Zellen ist sie gleich gut oder besser als die gewürfelte.
* An der Skalarstrecke ist das Kippen bei σ = 0,3 und 1 (4 Episoden) seltener als am Wagen: höchstens 3 % mit der Basislinie aus demselben Stapel, bis 9 % mit der aus dem Nachbarstapel.
* Bei wenigen Episoden verkürzt eine Basislinie, die aus demselben Stapel geschätzt wird, die Schätzung im Mittel (Tabelle oben). In den gemessenen Fällen ohne Stellgrenze bleibt die Richtung erhalten, die Länge nicht.

## Tests

169 Tests (`pytest tests/`), einige Minuten Laufzeit:

* **Kern:** die Prüfungen des gemeinsamen Codes der Reihe (Zufall, Riccati, Gradienten, Episoden, Gitter, REINFORCE).
* **Orakel:** jede Kerngröße auf einem zweiten Weg: Horizontkosten und Gradient aus der Vorwärtsrechnung der Momente, Schätzer als Schleife in reinem Python und gegen einen Schritt des Kerns, Basislinie mit `lstsq`, Stabilität mit dem Jury-Kriterium, Kosten mit der Iteration der Kovarianz, Score an der Grenze per Quadratur, Handbeispiel in Bruchrechnung.
* **Verdikte und Presets:** jede Schwelle und Zahl an gesetzten Werten; je Preset die erwartete Verdikt-Zeile.
* **Oberfläche:** AppTest (Start, jedes Preset, Permalink, Regler an den Grenzen, PDF erst auf Klick), Layout, Footer, Laufzeit-Importe.
* **Zahlen der Befunde:** `tests/test_claims.py`.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `app.py` | Streamlit-App |
| `gap_rng.py`, `gap_welt.py`, `gap_verfahren.py` | Zufall (SplitMix64), Strecken und exakte Werte, REINFORCE (gemeinsamer Code der Reihe, unverändert) |
| `gap_exakt.py` | Kosten über den Horizont, Gradient, bester Schritt, Stabilität vieler Regeln |
| `gap_schaetzer.py` | Gradientenschätzer mit Basislinien, stapelweise |
| `gap_grenze.py` | Stellgrenze: Zustandsgitter, Kosten vieler Regeln |
| `gap_hand.py` | Handbeispiel in Bruchrechnung |
| `gap_messung.py`, `tools/gap_erzeugen.py` | Messreihen nach `gap_daten.json`, mit `--check` |
| `gap_daten.json`, `gap_tabelle.py` | vorgerechnete Messreihen und Zugriff |
| `gap_evaluation.py` | Verdikte (reine Funktionen) und live gerechnete Teile |
| `gap_constants.py`, `gap_presets.py` | Regler, Presets, Farben; Permalink und Schnellstart |
| `gap_visualization.py`, `gap_layout.py`, `gap_pdf_export.py` | Abbildungen, fester Kopf, PDF-Bericht |
| `modul_frisch.py` | lädt geänderte Module nach einem Update neu |
| `tests/` | Handwerte, Orakel, Verdikte, Presets, Oberfläche, Zahlen dieser README |

## Bewusst nicht enthalten

* Natürlicher Gradient, Kritiker statt Würfeln, Modellschätzung und Suche ohne Gradient: eigene Demos derselben Reihe.
* Neuronale Netze, Zielnetze, Erfahrungsspeicher.
* Gestufte Aktionen (Vorgänger der Reihe). Die Regelungs-Reihe mit bekanntem Modell steht daneben; `monte-carlo-gradient-demo` behandelt das Rauschen der Schätzer allgemein, `policy-gradient-demo` und `actor-critic-demo` behandeln wenige Richtungen als Aktionen.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py --server.port 12801
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly, NumPy und fpdf2.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
