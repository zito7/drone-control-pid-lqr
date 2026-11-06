"""Simulation en boucle fermée, scénarios et métriques de performance.

Le contrôleur est échantillonné à période fixe (bloqueur d'ordre zéro), comme sur
un vrai autopilote ; la dynamique non linéaire est intégrée par Runge-Kutta 4.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .model import QuadParams, dynamics, mix, unmix

Vector = Callable[[float], tuple[float, float, float, float]]
Wind = Callable[[float], tuple[float, float]]


def no_wind(_t: float) -> tuple[float, float]:
    return 0.0, 0.0


@dataclass(frozen=True)
class Scenario:
    name: str
    duration: float
    reference: Vector  # t -> (y, z, ẏ, ż)
    wind: Wind = no_wind
    description: str = ""


def step_scenario(y: float = 2.0, z: float = 1.0, at: float = 0.5, duration: float = 8.0
                  ) -> Scenario:
    return Scenario("Échelon", duration,
                    lambda t: (y, z, 0.0, 0.0) if t >= at else (0.0, 0.0, 0.0, 0.0),
                    description=f"Déplacement de {y} m latéralement et {z} m verticalement.")


def constant_wind_scenario(speed: float = 5.0, at: float = 1.0, duration: float = 12.0
                           ) -> Scenario:
    return Scenario("Vent constant", duration, lambda t: (0.0, 0.0, 0.0, 0.0),
                    lambda t: (speed if t >= at else 0.0, 0.0),
                    description=f"Vent latéral de {speed} m/s à partir de t = {at} s, "
                                "consigne de maintien en position.")


def gust_scenario(peak: float = 8.0, at: float = 1.0, length: float = 2.0, duration: float = 8.0
                  ) -> Scenario:
    """Rafale « 1 - cosinus », forme normalisée utilisée en certification aéronautique."""
    def wind(t: float) -> tuple[float, float]:
        s = t - at
        return (0.5 * peak * (1 - math.cos(2 * math.pi * s / length))
                if 0 <= s <= length else 0.0, 0.0)

    return Scenario("Rafale", duration, lambda t: (0.0, 0.0, 0.0, 0.0), wind,
                    description=f"Rafale 1 - cos de {peak} m/s sur {length} s.")


def circle_scenario(radius: float = 1.5, period: float = 8.0, duration: float = 16.0
                    ) -> Scenario:
    w = 2 * math.pi / period
    return Scenario("Cercle", duration,
                    lambda t: (radius * math.sin(w * t), radius * (1 - math.cos(w * t)),
                               radius * w * math.cos(w * t), radius * w * math.sin(w * t)),
                    description=f"Suivi d'un cercle de {radius} m de rayon en {period} s.")


SCENARIOS = {
    "Échelon": step_scenario,
    "Vent constant": constant_wind_scenario,
    "Rafale": gust_scenario,
    "Cercle": circle_scenario,
}


@dataclass
class Result:
    controller: str
    t: np.ndarray
    x: np.ndarray  # (N, 6)
    ref: np.ndarray  # (N, 4)
    rotors: np.ndarray  # (N, 2) poussées appliquées (après saturation)
    wind: np.ndarray  # (N, 2)
    params: QuadParams

    @property
    def error(self) -> np.ndarray:
        return self.x[:, :2] - self.ref[:, :2]


def simulate(params: QuadParams, controller, scenario: Scenario, dt: float = 0.005,
             x0: np.ndarray | None = None) -> Result:
    """Boucle fermée : à chaque pas, mesure -> commande -> mélange/saturation -> RK4."""
    controller.reset()
    n = int(round(scenario.duration / dt)) + 1
    t = np.arange(n) * dt
    X = np.zeros((n, 6))
    X[0] = np.zeros(6) if x0 is None else x0
    refs = np.array([scenario.reference(tk) for tk in t])
    winds = np.array([scenario.wind(tk) for tk in t])
    rotors = np.zeros((n, 2))

    for k in range(n - 1):
        F_cmd, M_cmd = controller(X[k], refs[k])
        f1, f2 = mix(F_cmd, M_cmd, params)
        rotors[k] = f1, f2
        F, M = unmix(f1, f2, params)
        w0, w1 = tuple(winds[k]), tuple(winds[k + 1])
        wm = ((w0[0] + w1[0]) / 2, (w0[1] + w1[1]) / 2)
        x = X[k]
        k1 = dynamics(x, F, M, w0, params)
        k2 = dynamics(x + dt / 2 * k1, F, M, wm, params)
        k3 = dynamics(x + dt / 2 * k2, F, M, wm, params)
        k4 = dynamics(x + dt * k3, F, M, w1, params)
        X[k + 1] = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    rotors[-1] = rotors[-2]
    return Result(controller.name, t, X, refs, rotors, winds, params)


def step_metrics(r: Result, axis: int, start: float, target: float) -> dict[str, float]:
    """Dépassement [%], temps de montée 10-90 % et temps de réponse à 2 % [s]."""
    mask = r.t >= start
    t, y = r.t[mask] - start, r.x[mask, axis]
    overshoot = max(0.0, (y.max() - target) / target * 100) if target else 0.0
    t10 = t[np.argmax(y >= 0.1 * target)]
    t90 = t[np.argmax(y >= 0.9 * target)] if (y >= 0.9 * target).any() else math.nan
    outside = np.flatnonzero(np.abs(y - target) > 0.02 * abs(target))
    settling = t[outside[-1] + 1] if len(outside) and outside[-1] + 1 < len(t) else (
        math.nan if len(outside) else 0.0)
    return {"dépassement [%]": overshoot, "temps de montée [s]": t90 - t10,
            "temps de réponse 2 % [s]": settling}


def metrics(r: Result, last: float = 1.0) -> dict[str, float]:
    """Indicateurs communs à tous les scénarios."""
    err = np.linalg.norm(r.error, axis=1)
    dt = r.t[1] - r.t[0]
    tail = r.t >= r.t[-1] - last
    sat = np.mean((r.rotors <= 1e-9) | (r.rotors >= r.params.max_rotor_thrust - 1e-9))
    return {
        "erreur max [m]": float(err.max()),
        "erreur RMS [m]": float(np.sqrt(np.mean(err**2))),
        "erreur finale [m]": float(err[tail].mean()),
        "inclinaison max [°]": float(np.degrees(np.abs(r.x[:, 2]).max())),
        "énergie de commande [N²*s]": float(np.sum(r.rotors**2) * dt),
        "saturation [%]": float(100 * sat),
    }
