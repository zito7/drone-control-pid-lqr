import math

import numpy as np
import pytest

from drone_control import LQR, SCENARIOS, CascadePID, QuadParams, metrics, simulate, step_metrics
from drone_control.controllers import DEFAULT_Q, DEFAULT_R
from drone_control.model import linearize

P = QuadParams()
DT = 0.005


def all_controllers(p=P):
    return [CascadePID(p, DT), LQR(p, DT), LQR(p, DT, integral=True)]


def test_lqr_solves_riccati_and_is_stable():
    c = LQR(P, DT)
    A, B = linearize(P)
    Q, R = np.diag(DEFAULT_Q), np.diag(DEFAULT_R)
    residual = A.T @ c.P + c.P @ A - c.P @ B @ np.linalg.solve(R, B.T) @ c.P + Q
    assert np.abs(residual).max() < 1e-8
    assert np.all(c.closed_loop_poles().real < 0)
    assert np.all(LQR(P, DT, integral=True).closed_loop_poles().real < 0)


def test_lqr_vertical_channel_matches_double_integrator_formula():
    """Sans traînée, l'axe z est un double intégrateur découplé, ż̇ = δF/m. Pour
    J = ∫ q₁ z² + q₂ ż² + r δF² dt, la solution analytique est, avec a = δF/m et r' = r m² :
    K_a = [√(q₁/r'), √(q₂/r' + 2√(q₁/r'))], et K = m K_a."""
    p = QuadParams(drag=0.0, mass=1.3)
    c = LQR(p, DT)
    q1, q2, r = DEFAULT_Q[1], DEFAULT_Q[4], DEFAULT_R[0] * p.mass**2
    expected = p.mass * np.array([math.sqrt(q1 / r), math.sqrt(q2 / r + 2 * math.sqrt(q1 / r))])
    assert c.K[0, [1, 4]] == pytest.approx(expected, rel=1e-9)
    assert c.K[0, [0, 2, 3, 5]] == pytest.approx(0, abs=1e-9)  # z découplé de y et θ


def test_lqr_wind_offset_matches_linear_prediction():
    """Sous vent constant, le LQR garde une erreur statique. Le modèle linéaire la prédit :
    0 = (A - BK) x + E d  =>  x = -(A - BK)⁻¹ E d, avec d = c w / m sur ÿ."""
    wind = 5.0
    c = LQR(P, DT)
    A, B = linearize(P)
    E = np.zeros(6)
    E[3] = P.drag * wind / P.mass
    x_ss = -np.linalg.solve(A - B @ c.K, E)
    r = simulate(P, c, SCENARIOS["Vent constant"](speed=wind))
    assert abs(x_ss[0]) > 0.1
    assert r.x[-1, 0] == pytest.approx(x_ss[0], rel=0.02)


def test_integral_action_removes_wind_offset():
    sc = SCENARIOS["Vent constant"]()
    for c in (CascadePID(P, DT), LQR(P, DT, integral=True)):
        assert metrics(simulate(P, c, sc))["erreur finale [m]"] < 0.005, c.name
    assert metrics(simulate(P, LQR(P, DT), sc))["erreur finale [m]"] > 0.1


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_every_controller_is_stable_and_respects_limits(name):
    sc = SCENARIOS[name]()
    for c in all_controllers():
        r = simulate(P, c, sc)
        assert np.all(np.isfinite(r.x)), c.name
        assert np.all((r.rotors >= 0) & (r.rotors <= P.max_rotor_thrust)), c.name
        m = metrics(r)
        assert m["inclinaison max [°]"] < 45, c.name
        assert m["erreur max [m]"] < 2.5, c.name


def test_step_response_converges_and_lqr_does_not_overshoot():
    sc = SCENARIOS["Échelon"]()
    for c in all_controllers():
        r = simulate(P, c, sc)
        assert metrics(r)["erreur finale [m]"] < 0.02, c.name
    sm = step_metrics(simulate(P, LQR(P, DT), sc), axis=0, start=0.5, target=2.0)
    assert sm["dépassement [%]"] < 1.0
    assert sm["temps de réponse 2 % [s]"] < 2.5


def test_time_step_convergence():
    sc = SCENARIOS["Rafale"]()
    coarse = simulate(P, LQR(P, 0.01), sc, dt=0.01)
    fine = simulate(P, LQR(P, 0.0025), sc, dt=0.0025)
    assert metrics(coarse)["erreur max [m]"] == pytest.approx(metrics(fine)["erreur max [m]"],
                                                             rel=0.02)


def test_step_metrics_on_known_first_order_response():
    """y = 1 - e^(-t/τ) : montée 10-90 % = τ ln 9, réponse à 2 % = τ ln 50."""
    from drone_control.simulation import Result

    tau = 0.5
    t = np.arange(0, 6, 0.001)
    x = np.zeros((len(t), 6))
    x[:, 0] = 1 - np.exp(-t / tau)
    r = Result("test", t, x, np.zeros((len(t), 4)), np.ones((len(t), 2)), np.zeros((len(t), 2)),
               P)
    sm = step_metrics(r, 0, 0.0, 1.0)
    assert sm["dépassement [%]"] == 0
    assert sm["temps de montée [s]"] == pytest.approx(tau * math.log(9), abs=2e-3)
    assert sm["temps de réponse 2 % [s]"] == pytest.approx(tau * math.log(50), abs=2e-3)
