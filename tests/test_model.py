import math

import numpy as np
import pytest

from drone_control import QuadParams, dynamics, linearize, mix
from drone_control.model import G, unmix

P = QuadParams()


def test_hover_is_an_equilibrium():
    assert np.allclose(dynamics(np.zeros(6), P.hover_thrust, 0.0, (0, 0), P), 0)


def test_linearization_matches_numerical_jacobian():
    A, B = linearize(P)
    x0, u0, eps = np.zeros(6), np.array([P.hover_thrust, 0.0]), 1e-6

    def f(x, u):
        return dynamics(x, u[0], u[1], (0, 0), P)

    A_num = np.column_stack([(f(x0 + eps * e, u0) - f(x0 - eps * e, u0)) / (2 * eps)
                             for e in np.eye(6)])
    B_num = np.column_stack([(f(x0, u0 + eps * e) - f(x0, u0 - eps * e)) / (2 * eps)
                             for e in np.eye(2)])
    assert np.allclose(A, A_num, atol=1e-6)
    assert np.allclose(B, B_num, atol=1e-6)


def test_tilted_thrust_pushes_towards_negative_y():
    xdot = dynamics(np.array([0, 0, math.radians(10), 0, 0, 0]), P.hover_thrust, 0, (0, 0), P)
    assert xdot[3] < 0


def test_wind_force_is_drag_on_relative_velocity():
    xdot = dynamics(np.zeros(6), P.hover_thrust, 0.0, (4.0, 0.0), P)
    assert xdot[3] == pytest.approx(P.drag * 4.0 / P.mass)


def test_mix_round_trip_and_saturation():
    f1, f2 = mix(10.0, 0.4, P)
    assert unmix(f1, f2, P) == pytest.approx((10.0, 0.4))
    assert mix(100.0, 0.0, P) == (P.max_rotor_thrust, P.max_rotor_thrust)
    assert mix(-5.0, 0.0, P) == (0.0, 0.0)


def test_free_fall_and_constant_torque_with_rk4():
    """Solutions analytiques : chute libre z = −g t²/2, rotation θ = M t² / (2 I)."""
    from drone_control.simulation import Scenario, simulate

    class Constant:
        name = "constante"

        def __init__(self, F, M):
            self.F, self.M = F, M

        def reset(self):
            pass

        def __call__(self, x, ref):
            return self.F, self.M

    p = QuadParams(drag=0.0)
    sc = Scenario("libre", 1.0, lambda t: (0, 0, 0, 0))
    r = simulate(p, Constant(0.0, 0.0), sc)
    assert r.x[-1, 1] == pytest.approx(-0.5 * G, rel=1e-9)
    M = 0.02  # rotors à 4,855 et 4,955 N : pas de saturation
    r = simulate(p, Constant(p.hover_thrust, M), Scenario("rot", 0.3, lambda t: (0, 0, 0, 0)))
    assert r.x[-1, 2] == pytest.approx(M * 0.3**2 / (2 * p.inertia), rel=1e-9)
