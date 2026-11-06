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

st.set_page_config(page_title="Drone : PID vs LQR", page_icon="🚁", layout="wide")
COLORS = {"PID en cascade": "#e8833a", "LQR": "#2a6fdb", "LQI (LQR + intégrale)": "#2a9d8f"}
DT = 0.005

# --- Paramètres ---------------------------------------------------------------

st.sidebar.header("🎯 Scénario")
scenario_name = st.sidebar.selectbox("Scénario", list(SCENARIOS), key="scenario")
if scenario_name == "Échelon":
    sc = SCENARIOS[scenario_name](y=st.sidebar.slider("Déplacement latéral [m]", 0.5, 4.0, 2.0),
                                  z=st.sidebar.slider("Déplacement vertical [m]", 0.0, 3.0, 1.0))
elif scenario_name == "Vent constant":
    sc = SCENARIOS[scenario_name](speed=st.sidebar.slider("Vent [m/s]", 0.0, 12.0, 5.0,
                                                          key="wind"))
elif scenario_name == "Rafale":
    sc = SCENARIOS[scenario_name](peak=st.sidebar.slider("Pic de la rafale [m/s]", 0.0, 15.0, 8.0),
                                  length=st.sidebar.slider("Durée [s]", 0.5, 4.0, 2.0))
else:
    sc = SCENARIOS[scenario_name](radius=st.sidebar.slider("Rayon [m]", 0.5, 3.0, 1.5),
                                  period=st.sidebar.slider("Période [s]", 4.0, 16.0, 8.0))

st.sidebar.header("🚁 Drone")
params = QuadParams(
    mass=st.sidebar.slider("Masse [kg]", 0.5, 2.0, 1.0, 0.1),
    drag=st.sidebar.slider("Traînée [N·s/m]", 0.0, 1.0, 0.25, 0.05),
)
st.sidebar.caption("Bras de 0,2 m, inertie 0,01 kg·m², poussée max 9,81 N par rotor.")

st.sidebar.header("🎛️ Réglages")
with st.sidebar.expander("PID en cascade"):
    kp_y = st.slider("Kp latéral", 0.5, 10.0, 4.0, 0.5)
    ki_y = st.slider("Ki latéral", 0.0, 5.0, 1.5, 0.1)
    kd_y = st.slider("Kd latéral", 0.5, 10.0, 3.5, 0.5)
    kp_z = st.slider("Kp vertical", 0.5, 15.0, 6.0, 0.5)
    ki_z = st.slider("Ki vertical", 0.0, 8.0, 3.0, 0.5)
    kd_z = st.slider("Kd vertical", 0.5, 10.0, 4.0, 0.5)
with st.sidebar.expander("LQR / LQI"):
    st.caption("Plus un poids Q est grand, plus l'erreur correspondante est pénalisée ; "
               "plus R est grand, plus la commande est économe.")
    q_pos = st.select_slider("Q position", [1.0, 3.0, 10.0, 30.0, 100.0], DEFAULT_Q[0])
    q_ang = st.select_slider("Q angle", [0.1, 0.3, 1.0, 3.0, 10.0], DEFAULT_Q[2])
    q_vel = st.select_slider("Q vitesse", [0.1, 0.3, 1.0, 3.0, 10.0], DEFAULT_Q[3])
    r_thrust = st.select_slider("R poussée", [0.01, 0.03, 0.1, 0.3, 1.0], DEFAULT_R[0])
    q_int = st.select_slider("Q intégrale (LQI)", [0.5, 1.0, 4.0, 10.0, 30.0], DEFAULT_QI[0])

q = (q_pos, q_pos, q_ang, q_vel, q_vel, DEFAULT_Q[5])
r = (r_thrust, DEFAULT_R[1])
controllers = [
    CascadePID(params, DT, y=PID(kp_y, ki_y, kd_y), z=PID(kp_z, ki_z, kd_z)),
    LQR(params, DT, q=q, r=r),
    LQR(params, DT, q=q, r=r, integral=True, qi=(q_int, q_int)),
]
chosen = st.sidebar.multiselect("Contrôleurs affichés", [c.name for c in controllers],
                                default=[c.name for c in controllers], key="chosen")
controllers = [c for c in controllers if c.name in chosen]

st.title("Drone : PID vs LQR")
st.caption("Quadrirotor plan non linéaire · PID en cascade, LQR et LQI · vent, rafales, "
           "saturation des rotors · commande numérique à 200 Hz — [code source]"
           "(https://github.com/zito7/drone-control-pid-lqr)")
st.markdown(f"**{sc.name}** : {sc.description}")
if not controllers:
    st.info("Choisissez au moins un contrôleur.")
    st.stop()


@st.cache_data(show_spinner="Simulation…", max_entries=64)
def run(_controller, key: str, _params, _sc):
    return simulate(_params, _controller, _sc, DT)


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
xr = [all_y.min() - pad, all_y.max() + pad]
zr = [all_z.min() - pad, all_z.max() + pad]


def frame_data(k: int) -> list[go.Scatter]:
    data = [go.Scatter(x=[results[0].ref[k, 0]], y=[results[0].ref[k, 1]], mode="markers",
                       marker=dict(symbol="x", size=12, color="black"), name="consigne")]
    for res in results:
        sy, sz = drone_shape(res.x[k])
        data.append(go.Scatter(x=sy, y=sz, mode="lines+markers", name=res.controller,
                               line=dict(color=COLORS[res.controller], width=4),
                               marker=dict(size=7)))
    for res in results:
        data.append(go.Scatter(x=res.x[: k + 1 : stride, 0], y=res.x[: k + 1 : stride, 1],
                               mode="lines", showlegend=False, hoverinfo="skip",
                               line=dict(color=COLORS[res.controller], width=1, dash="dot")))
    return data


anim = go.Figure(data=frame_data(0),
                 frames=[go.Frame(data=frame_data(k), name=f"{results[0].t[k]:.2f}")
                         for k in idx])
anim.update_layout(
    height=520, margin=dict(t=60, b=20),
    xaxis=dict(range=xr, title="y [m]"), yaxis=dict(range=zr, title="z [m]", scaleanchor="x"),
    legend=dict(orientation="h", x=1, xanchor="right", y=1.1),
    updatemenus=[dict(type="buttons", x=0, y=1.14, xanchor="left", direction="left", buttons=[
        dict(label="▶ Lecture", method="animate",
             args=[None, dict(frame=dict(duration=50, redraw=False), fromcurrent=True,
                              transition=dict(duration=0))]),
        dict(label="⏸ Pause", method="animate",
             args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")]),
    ])],
    sliders=[dict(currentvalue=dict(prefix="t = ", suffix=" s"), pad=dict(t=40),
                  steps=[dict(label=f.name, method="animate",
                              args=[[f.name], dict(mode="immediate", frame=dict(duration=0))])
                         for f in anim.frames[::4]])],
)

st.plotly_chart(anim, width="stretch")
if scenario_name in ("Vent constant", "Rafale"):
    st.caption("Le vent souffle vers +y : il pousse le drone vers la droite.")

# --- Métriques ----------------------------------------------------------------

rows = []
for res in results:
    m = metrics(res)
    row = {"contrôleur": res.controller,
           **{k: round(v, 3) for k, v in m.items() if k != "énergie de commande [N²·s]"}}
    if scenario_name == "Échelon":
        target = sc.reference(sc.duration)[0]
        sm = step_metrics(res, 0, 0.5, target)
        row["dépassement y [%]"] = round(sm["dépassement [%]"], 1)
        row["réponse 2 % y [s]"] = round(sm["temps de réponse 2 % [s]"], 2)
    rows.append(row)
st.subheader("Performances")
st.dataframe(pd.DataFrame(rows).set_index("contrôleur"), width="stretch")
st.caption("Erreur = distance entre le drone et la consigne. Erreur finale = moyenne sur la "
              "dernière seconde. Saturation = part du temps où un rotor est à 0 ou au maximum.")

# --- Réponses temporelles ------------------------------------------------------

fig = make_subplots(rows=2, cols=2, shared_xaxes=True, vertical_spacing=0.1,
                    subplot_titles=("Position latérale y [m]", "Altitude z [m]",
                                    "Inclinaison θ [°]", "Poussée des rotors [N]"))
ref = results[0].ref
fig.add_trace(go.Scatter(x=results[0].t, y=ref[:, 0], name="consigne",
                         line=dict(color="black", dash="dash", width=1)), 1, 1)
fig.add_trace(go.Scatter(x=results[0].t, y=ref[:, 1], showlegend=False,
                         line=dict(color="black", dash="dash", width=1)), 1, 2)
for res in results:
    col = COLORS[res.controller]
    kw = dict(line=dict(color=col, width=2), legendgroup=res.controller)
    fig.add_trace(go.Scatter(x=res.t, y=res.x[:, 0], name=res.controller, **kw), 1, 1)
    fig.add_trace(go.Scatter(x=res.t, y=res.x[:, 1], showlegend=False, **kw), 1, 2)
    fig.add_trace(go.Scatter(x=res.t, y=np.degrees(res.x[:, 2]), showlegend=False, **kw), 2, 1)
    for j, dash in ((0, "solid"), (1, "dot")):
        fig.add_trace(go.Scatter(x=res.t, y=res.rotors[:, j], showlegend=False,
                                 line=dict(color=col, width=1.5, dash=dash),
                                 legendgroup=res.controller), 2, 2)
fig.add_hline(y=params.max_rotor_thrust, line=dict(color="gray", dash="dot"), row=2, col=2)
fig.update_xaxes(title_text="Temps [s]", row=2)
fig.update_layout(height=620, margin=dict(t=40, b=40), legend=dict(orientation="h", y=-0.1))
st.plotly_chart(fig, width="stretch")
st.caption("Poussée des rotors : trait plein = rotor gauche, pointillé = rotor droit ; la ligne "
           "grise marque la poussée maximale.")

with st.expander("Pôles en boucle fermée du LQR (modèle linéarisé)"):
    lqr = next((c for c in controllers if c.name == "LQR"), LQR(params, DT, q=q, r=r))
    poles = lqr.closed_loop_poles()
    st.dataframe(pd.DataFrame({"partie réelle": poles.real.round(3),
                               "partie imaginaire": poles.imag.round(3)}), hide_index=True)
    st.caption("Toutes les parties réelles sont négatives : le système linéarisé est stable. "
               f"Gain K =\n\n{np.array2string(lqr.K, precision=2, suppress_small=True)}")
