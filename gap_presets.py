"""Permalink (Begrenzen und Einrasten auf die Reglerstufen), Presets und Zufalls-Seed-Knopf (Standardmuster aus dem Demo-Portfolio)."""

import math
import random
from dataclasses import dataclass

import streamlit as st

import gap_constants as C


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: type
    default: object
    lo: object
    hi: object
    optionen: tuple | None = None      # bei Auswahlreglern: nur diese Werte sind erlaubt


def _auswahl(url_param, caster, default, optionen):
    return SettingSpec(url_param, caster, default, optionen[0], optionen[-1], tuple(optionen))


SETTING_SPECS = {
    "sigma1_wahl": _auswahl("s1", float, C.DEFAULT_SIGMA, C.SIGMA_WERTE),
    "basis_wahl": _auswahl("b", str, C.DEFAULT_BASIS, C.BASEN),
    "episoden_wahl": _auswahl("e", int, C.E, C.E1_EPISODEN),
    "start_wahl": _auswahl("st", str, "nah", C.STARTS),
    "faktor_wahl": _auswahl("f", float, 1.0, C.ALPHA_FAKTOREN),
    "sigma2_wahl": _auswahl("s2", float, C.DEFAULT_SIGMA, C.E2_SIGMA),
    "um_wahl": _auswahl("um", float, 0.5, C.U_MAXE),
    "sigma3_wahl": _auswahl("s3", float, 0.3, C.E3_SIGMA),
    "k3_wahl": _auswahl("k", float, C.E3_K[0], C.E3_K),
    "stoer_wahl": _auswahl("s", float, C.DEFAULT_STOERUNG, C.STOERUNGEN),
    "basis4_wahl": _auswahl("b4", str, C.DEFAULT_BASIS, C.BASEN),
    "seed_input": SettingSpec("seed", int, C.DEFAULT_SEED, 0, C.SEED_MAX),
}
PRESET_KEYS = {"sigma1": "sigma1_wahl", "basis": "basis_wahl", "episoden": "episoden_wahl", "start": "start_wahl", "faktor": "faktor_wahl",
               "sigma2": "sigma2_wahl", "um": "um_wahl", "sigma3": "sigma3_wahl", "k3": "k3_wahl", "stoer": "stoer_wahl", "basis4": "basis4_wahl",
               "seed": "seed_input"}


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def begrenze(spec: SettingSpec, roh):
    """Wert aus der Adresszeile: in den Typ wandeln, Zahlen auf die nächste erlaubte Stufe bzw. die Grenzen setzen; None, wenn unbrauchbar."""
    try:
        wert = spec.caster(roh)
    except (ValueError, TypeError, OverflowError):
        return None
    if spec.caster is float and not math.isfinite(wert):
        return None
    if spec.optionen is not None:
        if spec.caster is str:
            return wert if wert in spec.optionen else None
        return min(spec.optionen, key=lambda o: abs(o - wert))
    return min(spec.hi, max(spec.lo, wert))


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen, auf die Reglerstufen begrenzt."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            wert = begrenze(spec, qp[spec.url_param])
            if wert is not None:
                st.session_state[state_key] = wert
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            st.query_params[SETTING_SPECS[state_key].url_param] = str(value)
    except Exception:
        pass


def apply_preset(name):
    """Setzt JEDEN Regler: ein Preset ohne Eintrag für einen Regler meint dessen Standardwert (wie `aktives_preset`)."""
    for key, state_key in PRESET_KEYS.items():
        st.session_state[state_key] = C.PRESETS[name].get(key, SETTING_SPECS[state_key].default)


def aktives_preset():
    """Name des Presets, dessen Werte GENAU den aktuellen Einstellungen entsprechen, sonst None."""
    preset_key_of = {state_key: key for key, state_key in PRESET_KEYS.items()}
    for name, preset in C.PRESETS.items():
        if all(
            st.session_state.get(state_key, spec.default) == preset.get(preset_key_of.get(state_key), spec.default)
            for state_key, spec in SETTING_SPECS.items()
        ):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(
            name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
            type="primary" if aktiv == name else "secondary",
        )


def randomize_seed():
    st.session_state["seed_input"] = random.randint(0, C.SEED_MAX)
