"""Interface Streamlit : streamlit run streamlit_app.py"""

from __future__ import annotations

# Charge le code du dépôt (src/) plutôt qu'une copie installée : sur Streamlit Cloud,
# le paquet n'est réinstallé que si requirements.txt change, et une copie périmée
# provoquerait une ImportError après chaque ajout de fonction.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from drone_control import LQR, PID, SCENARIOS, CascadePID, QuadParams, metrics, simulate
from drone_control.controllers import DEFAULT_Q, DEFAULT_QI, DEFAULT_R
from drone_control.simulation import step_metrics

st.set_page_config(page_title="Drone : PID vs LQR", layout="wide")
COLORS = {"PID en cascade": "#e8833a", "LQR": "#2a6fdb", "LQI (LQR + intégrale)": "#2a9d8f"}
REF_COLOR = "#8a8a8a"  # gris lisible en mode clair comme en mode sombre
DT = 0.005

# --- Langue -------------------------------------------------------------------

top_left, top_right = st.columns([5, 1])
LANG = "en" if top_right.segmented_control(
    "Langue", ["FR", "EN"], default="FR", key="lang", label_visibility="collapsed") == "EN" \
    else "fr"


def tr(fr: str, en: str) -> str:
    return fr if LANG == "fr" else en


# --- Bouton des réglages bien visible ------------------------------------------
# Sur téléphone, la barre latérale est repliée et le petit « » » en haut à gauche passe
# inaperçu. On le transforme en vrai bouton « ⚙️ Réglages » qui pulse doucement, et on
# ajoute un indice sous le titre (seulement sur petit écran).
st.markdown(f"""
<style>
[data-testid="stExpandSidebarButton"] {{
  display: inline-flex !important; align-items: center; gap: 6px;
  width: auto !important; height: 38px !important; padding: 0 14px 0 10px !important;
  border-radius: 999px !important; background: #2a6fdb !important; color: #fff !important;
  box-shadow: 0 0 0 0 rgba(42,111,219,.55); animation: reglages-pulse 2.2s ease-out infinite;
}}
[data-testid="stExpandSidebarButton"] svg {{ fill: #fff !important; color: #fff !important; }}
[data-testid="stExpandSidebarButton"]::after {{
  content: "⚙️ {tr('Réglages', 'Settings')}"; font: 600 14px sans-serif; white-space: nowrap;
}}
@keyframes reglages-pulse {{
  0% {{ box-shadow: 0 0 0 0 rgba(42,111,219,.55); }}
  70% {{ box-shadow: 0 0 0 12px rgba(42,111,219,0); }}
  100% {{ box-shadow: 0 0 0 0 rgba(42,111,219,0); }}
}}
.indice-reglages {{ display: none; }}
@media (max-width: 760px) {{
  .indice-reglages {{ display: block; margin: 4px 0 10px; padding: 10px 14px; border-radius: 10px;
    background: rgba(42,111,219,.12); border: 1px solid rgba(42,111,219,.35); font-size: 14px; }}
}}
</style>
<div class="indice-reglages">👈 {tr("Touche <b>⚙️ Réglages</b> en haut à gauche pour choisir le scénario, le drone et les gains des pilotes.",
                                  "Tap <b>⚙️ Settings</b> at the top left to pick the scenario, the drone and the autopilot gains.")}</div>
""", unsafe_allow_html=True)


def num(x: float, fmt: str = ".1f") -> str:
    s = format(x, fmt)
    return s.replace(",", " ").replace(".", ",") if LANG == "fr" else s


# Les noms viennent du simulateur, en français ; on les garde comme identifiants
# et on ne traduit que l'affichage.
SCENARIO_NAMES = {"Échelon": "Step", "Vent constant": "Steady wind", "Rafale": "Gust",
                  "Cercle": "Circle"}
CONTROLLER_NAMES = {"PID en cascade": "Cascaded PID", "LQR": "LQR",
                    "LQI (LQR + intégrale)": "LQI (LQR + integral)"}
METRIC_NAMES = {"erreur max [m]": "max error [m]", "erreur RMS [m]": "RMS error [m]",
                "erreur finale [m]": "final error [m]", "inclinaison max [°]": "max tilt [°]",
                "saturation [%]": "saturation [%]"}


def keyed(base: str) -> str:
    """Identifiant de widget propre à chaque langue, avec la sélection reprise de l'autre.

    Streamlit garde l'affichage des options d'une liste tant que son identifiant ne change
    pas : sans ça, les noms restaient en français après le passage à l'anglais.
    """
    key = base if LANG == "fr" else f"{base}_en"
    other = f"{base}_en" if LANG == "fr" else base
    switched = st.session_state.get("_last_lang", LANG) != LANG
    if other in st.session_state and (switched or key not in st.session_state):
        st.session_state[key] = st.session_state[other]
    return key


def scenario_label(name: str) -> str:
    return tr(name, SCENARIO_NAMES[name])


def controller_label(name: str) -> str:
    return tr(name, CONTROLLER_NAMES[name])


# --- Paramètres ---------------------------------------------------------------

st.sidebar.header(tr("Scénario", "Scenario"))
scenario_name = st.sidebar.selectbox(tr("Scénario", "Scenario"), list(SCENARIOS),
                                     key=keyed("scenario"), format_func=scenario_label,
                                     label_visibility="collapsed")
if scenario_name == "Échelon":
    dy = st.sidebar.slider(tr("Déplacement sur le côté [m]", "Sideways move [m]"), 0.5, 4.0, 2.0)
    dz = st.sidebar.slider(tr("Déplacement vers le haut [m]", "Upward move [m]"), 0.0, 3.0, 1.0)
    sc = SCENARIOS[scenario_name](y=dy, z=dz)
    story = tr(f"Le drone doit se déplacer de {num(dy)} m sur le côté et de {num(dz)} m vers le "
               "haut, le plus vite possible sans dépasser sa cible.",
               f"The drone must move {num(dy)} m sideways and {num(dz)} m up, as fast as "
               "possible without overshooting.")
elif scenario_name == "Vent constant":
    wind = st.sidebar.slider(tr("Vent [m/s]", "Wind [m/s]"), 0.0, 12.0, 5.0, key="wind")
    sc = SCENARIOS[scenario_name](speed=wind)
    story = tr(f"Un vent de {num(wind)} m/s se lève après 1 seconde. Le drone doit rester sur "
               "place.",
               f"A {num(wind)} m/s wind picks up after 1 second. The drone must hold its "
               "position.")
elif scenario_name == "Rafale":
    peak = st.sidebar.slider(tr("Force de la rafale [m/s]", "Gust strength [m/s]"), 0.0, 15.0,
                             8.0)
    length = st.sidebar.slider(tr("Durée de la rafale [s]", "Gust duration [s]"), 0.5, 4.0, 2.0)
    sc = SCENARIOS[scenario_name](peak=peak, length=length)
    story = tr(f"Une rafale monte jusqu'à {num(peak)} m/s pendant {num(length)} s. Le drone doit "
               "rester sur place.",
               f"A gust builds up to {num(peak)} m/s over {num(length)} s. The drone must "
               "hold its position.")
else:
    radius = st.sidebar.slider(tr("Rayon [m]", "Radius [m]"), 0.5, 3.0, 1.5)
    period = st.sidebar.slider(tr("Durée d'un tour [s]", "Time per lap [s]"), 4.0, 16.0, 8.0)
    sc = SCENARIOS[scenario_name](radius=radius, period=period)
    story = tr(f"Le drone doit suivre un cercle de {num(radius)} m de rayon, un tour toutes les "
               f"{num(period, '.0f')} s.",
               f"The drone must follow a circle of {num(radius)} m radius, one lap every "
               f"{num(period, '.0f')} s.")

st.sidebar.header("Drone")
params = QuadParams(
    mass=st.sidebar.slider(tr("Masse [kg]", "Mass [kg]"), 0.5, 2.0, 1.0, 0.1),
    drag=st.sidebar.slider(tr("Traînée [N*s/m]", "Drag [N*s/m]"), 0.0, 1.0, 0.25, 0.05),
)
st.sidebar.caption(tr("Bras de 0,2 m, inertie de 0,01 kg*m², poussée maximale de 9,81 N par "
                      "rotor.",
                      "0.2 m arms, 0.01 kg*m² inertia, 9.81 N max thrust per rotor."))

st.sidebar.header(tr("Réglages", "Tuning"))
with st.sidebar.expander(controller_label("PID en cascade")):
    kp_y = st.slider(tr("Kp sur le côté", "Kp sideways"), 0.5, 10.0, 4.0, 0.5)
    ki_y = st.slider(tr("Ki sur le côté", "Ki sideways"), 0.0, 5.0, 1.5, 0.1)
    kd_y = st.slider(tr("Kd sur le côté", "Kd sideways"), 0.5, 10.0, 3.5, 0.5)
    kp_z = st.slider(tr("Kp en hauteur", "Kp vertical"), 0.5, 15.0, 6.0, 0.5)
    ki_z = st.slider(tr("Ki en hauteur", "Ki vertical"), 0.0, 8.0, 3.0, 0.5)
    kd_z = st.slider(tr("Kd en hauteur", "Kd vertical"), 0.5, 10.0, 4.0, 0.5)
with st.sidebar.expander("LQR / LQI"):
    st.caption(tr("Plus un poids Q est grand, plus l'erreur correspondante compte. Plus R est "
                  "grand, plus le pilote ménage ses moteurs.",
                  "The bigger a Q weight, the more that error matters. The bigger R, the "
                  "gentler the pilot is on its motors."))
    q_pos = st.select_slider("Q position", [1.0, 3.0, 10.0, 30.0, 100.0], DEFAULT_Q[0])
    q_ang = st.select_slider(tr("Q angle", "Q angle"), [0.1, 0.3, 1.0, 3.0, 10.0], DEFAULT_Q[2])
    q_vel = st.select_slider(tr("Q vitesse", "Q speed"), [0.1, 0.3, 1.0, 3.0, 10.0], DEFAULT_Q[3])
    r_thrust = st.select_slider(tr("R poussée", "R thrust"), [0.01, 0.03, 0.1, 0.3, 1.0],
                                DEFAULT_R[0])
    q_int = st.select_slider(tr("Q intégrale (LQI)", "Q integral (LQI)"),
                             [0.5, 1.0, 4.0, 10.0, 30.0], DEFAULT_QI[0])

q = (q_pos, q_pos, q_ang, q_vel, q_vel, DEFAULT_Q[5])
r = (r_thrust, DEFAULT_R[1])
controllers = [
    CascadePID(params, DT, y=PID(kp_y, ki_y, kd_y), z=PID(kp_z, ki_z, kd_z)),
    LQR(params, DT, q=q, r=r),
    LQR(params, DT, q=q, r=r, integral=True, qi=(q_int, q_int)),
]
chosen = st.sidebar.multiselect(tr("Pilotes affichés", "Pilots shown"),
                                [c.name for c in controllers],
                                default=None if keyed("chosen") in st.session_state
                                else [c.name for c in controllers], key=keyed("chosen"),
                                format_func=controller_label)
controllers = [c for c in controllers if c.name in chosen]

st.session_state["_last_lang"] = LANG
top_left.title("Drone : PID vs LQR")
st.caption(tr("Trois pilotes, le même drone, le même vent. Change les réglages dans la barre de "
              "gauche, puis appuie sur Lecture.",
              "Three pilots, the same drone, the same wind. Change the settings in the left "
              "panel, then press Play."))
st.markdown(f"**{scenario_label(scenario_name)}** : {story}" if LANG == "fr"
            else f"**{scenario_label(scenario_name)}**: {story}")
if not controllers:
    st.info(tr("Choisis au moins un pilote.", "Pick at least one pilot."))
    st.stop()


@st.cache_data(show_spinner=False, max_entries=64)
def run(_controller, key: str, _params, _sc):
    return simulate(_params, _controller, _sc, DT)


with st.spinner(tr("Simulation en cours...", "Simulating...")):
    results = [run(c, f"{c.name}|{c!r}|{params}|{sc.name}|{sc.description}", params, sc)
               for c in controllers]

# --- Animation ----------------------------------------------------------------

def drone_shape(x: np.ndarray, arm: float = 0.35) -> tuple[list[float], list[float]]:
    """Segment entre les deux rotors (bras exagéré pour la lisibilité) + mât de poussée."""
    y, z, th = x[0], x[1], x[2]
    c, s = math.cos(th), math.sin(th)
    return ([y - arm * c, y + arm * c, None, y, y - 0.25 * s],
            [z - arm * s, z + arm * s, None, z, z + 0.25 * c])


stride = max(1, int(0.05 / DT))
idx = np.arange(0, len(results[0].t), stride)
all_y = np.concatenate([res.x[:, 0] for res in results] + [results[0].ref[:, 0]])
all_z = np.concatenate([res.x[:, 1] for res in results] + [results[0].ref[:, 1]])
pad = 0.6
xr = [float(all_y.min() - pad), float(all_y.max() + pad)]
zr = [float(all_z.min() - pad), float(all_z.max() + pad)]
# Axes figés, répétés dans chaque image de l'animation : sans ça, la vue pouvait se
# zoomer sur un coin au lieu de montrer tout le vol.
# Même échelle sur les deux axes (le drone n'est pas déformé) : on laisse Plotly réduire la
# zone de dessin (constrain="domain") plutôt que de modifier les plages, qui restent fixes.
AXES = dict(xaxis=dict(range=xr, autorange=False, fixedrange=True, title="y [m]",
                       constrain="domain"),
            yaxis=dict(range=zr, autorange=False, fixedrange=True, title="z [m]",
                       scaleanchor="x", constrain="domain"))


def frame_data(k: int) -> list[go.Scatter]:
    data = [go.Scatter(x=[results[0].ref[k, 0]], y=[results[0].ref[k, 1]], mode="markers",
                       marker=dict(symbol="x", size=13, color=REF_COLOR),
                       name=tr("cible", "target"))]
    for res in results:
        sy, sz = drone_shape(res.x[k])
        data.append(go.Scatter(x=sy, y=sz, mode="lines+markers",
                               name=controller_label(res.controller),
                               line=dict(color=COLORS[res.controller], width=4),
                               marker=dict(size=7)))
    for res in results:
        data.append(go.Scatter(x=res.x[: k + 1 : stride, 0], y=res.x[: k + 1 : stride, 1],
                               mode="lines", showlegend=False, hoverinfo="skip",
                               line=dict(color=COLORS[res.controller], width=1, dash="dot")))
    return data


anim = go.Figure(data=frame_data(0),
                 frames=[go.Frame(data=frame_data(k), name=f"{results[0].t[k]:.2f}",
                                  layout=AXES) for k in idx])
BUTTON = dict(bgcolor="#2a6fdb", bordercolor="#2a6fdb", borderwidth=1,
              font=dict(color="white", size=14))
anim.update_layout(
    **AXES, height=560, margin=dict(t=70, b=20, l=50, r=20), dragmode=False,
    legend=dict(orientation="h", x=1, xanchor="right", y=1.13, yanchor="bottom"),
    updatemenus=[dict(
        type="buttons", direction="left", showactive=False, x=0, xanchor="left", y=1.13,
        yanchor="bottom", pad=dict(r=10, t=0), **BUTTON,
        buttons=[
            dict(label=tr("  Lecture  ", "  Play  "), method="animate",
                 args=[None, dict(frame=dict(duration=50, redraw=False), fromcurrent=True,
                                  transition=dict(duration=0))]),
            dict(label=tr("  Pause  ", "  Pause  "), method="animate",
                 args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")]),
        ])],
    sliders=[dict(currentvalue=dict(prefix="t = ", suffix=" s", font=dict(size=14)),
                  pad=dict(t=50), len=1.0, x=0,
                  steps=[dict(label=f.name, method="animate",
                              args=[[f.name], dict(mode="immediate", frame=dict(duration=0))])
                         for f in anim.frames[::4]])],
)

st.plotly_chart(anim, width="stretch", config={"displayModeBar": False, "scrollZoom": False})
if scenario_name in ("Vent constant", "Rafale"):
    st.caption(tr("Le vent souffle vers la droite. Glisse le curseur sous le graphique pour "
                  "revoir un instant précis.",
                  "The wind blows to the right. Drag the slider under the chart to replay a "
                  "given moment."))
else:
    st.caption(tr("Glisse le curseur sous le graphique pour revoir un instant précis.",
                  "Drag the slider under the chart to replay a given moment."))

# --- Métriques ----------------------------------------------------------------

rows = []
for res in results:
    m = metrics(res)
    row = {tr("pilote", "pilot"): controller_label(res.controller),
           **{tr(k, METRIC_NAMES[k]): round(v, 3) for k, v in m.items()
              if not k.startswith("énergie")}}
    if scenario_name == "Échelon":
        target = sc.reference(sc.duration)[0]
        sm = step_metrics(res, 0, 0.5, target)
        row[tr("dépassement [%]", "overshoot [%]")] = round(sm["dépassement [%]"], 1)
        row[tr("stabilisé après [s]", "settled after [s]")] = round(
            sm["temps de réponse 2 % [s]"], 2)
    rows.append(row)
st.subheader(tr("Qui s'en sort le mieux?", "Who does best?"))
st.dataframe(pd.DataFrame(rows).set_index(tr("pilote", "pilot")), width="stretch")
st.caption(tr("L'erreur est la distance entre le drone et sa cible. L'erreur finale est la "
              "moyenne sur la dernière seconde. La saturation est la part du temps où un rotor "
              "est à l'arrêt ou à fond.",
              "The error is the distance between the drone and its target. The final error is "
              "the average over the last second. Saturation is the share of time a rotor is "
              "off or at full power."))

# --- Réponses temporelles ------------------------------------------------------

fig = make_subplots(rows=2, cols=2, shared_xaxes=True, vertical_spacing=0.1,
                    subplot_titles=(tr("Position sur le côté y [m]", "Sideways position y [m]"),
                                    tr("Altitude z [m]", "Altitude z [m]"),
                                    tr("Inclinaison θ [°]", "Tilt θ [°]"),
                                    tr("Poussée des rotors [N]", "Rotor thrust [N]")))
ref = results[0].ref
fig.add_trace(go.Scatter(x=results[0].t, y=ref[:, 0], name=tr("cible", "target"),
                         line=dict(color=REF_COLOR, dash="dash", width=1.5)), 1, 1)
fig.add_trace(go.Scatter(x=results[0].t, y=ref[:, 1], showlegend=False,
                         line=dict(color=REF_COLOR, dash="dash", width=1.5)), 1, 2)
for res in results:
    col = COLORS[res.controller]
    kw = dict(line=dict(color=col, width=2), legendgroup=res.controller)
    fig.add_trace(go.Scatter(x=res.t, y=res.x[:, 0], name=controller_label(res.controller),
                             **kw), 1, 1)
    fig.add_trace(go.Scatter(x=res.t, y=res.x[:, 1], showlegend=False, **kw), 1, 2)
    fig.add_trace(go.Scatter(x=res.t, y=np.degrees(res.x[:, 2]), showlegend=False, **kw), 2, 1)
    for j, dash in ((0, "solid"), (1, "dot")):
        fig.add_trace(go.Scatter(x=res.t, y=res.rotors[:, j], showlegend=False,
                                 line=dict(color=col, width=1.5, dash=dash),
                                 legendgroup=res.controller), 2, 2)
fig.add_hline(y=params.max_rotor_thrust, line=dict(color=REF_COLOR, dash="dot"), row=2, col=2)
fig.update_xaxes(title_text=tr("Temps [s]", "Time [s]"), row=2, fixedrange=True)
fig.update_yaxes(fixedrange=True)
fig.update_layout(height=620, margin=dict(t=40, b=40), legend=dict(orientation="h", y=-0.1),
                  dragmode=False)
st.plotly_chart(fig, width="stretch", config={"displayModeBar": False, "scrollZoom": False})
st.caption(tr("Poussée des rotors : le trait plein est le rotor gauche, le pointillé le rotor "
              "droit, et la ligne grise la poussée maximale.",
              "Rotor thrust: the solid line is the left rotor, the dotted one the right rotor, "
              "and the grey line the maximum thrust."))

with st.expander(tr("Pour les curieux : les pôles du LQR", "For the curious: the LQR poles")):
    lqr = next((c for c in controllers if c.name == "LQR"), LQR(params, DT, q=q, r=r))
    poles = lqr.closed_loop_poles()
    st.dataframe(pd.DataFrame({tr("partie réelle", "real part"): poles.real.round(3),
                               tr("partie imaginaire", "imaginary part"): poles.imag.round(3)}),
                 hide_index=True)
    st.caption(tr("Toutes les parties réelles sont négatives : autour du vol stationnaire, le "
                  "système est stable. Gain K :",
                  "All real parts are negative: around hover, the system is stable. Gain K:")
               + f"\n\n{np.array2string(lqr.K, precision=2, suppress_small=True)}")
