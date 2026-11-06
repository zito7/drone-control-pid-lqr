"""Modèle de quadrirotor plan (mouvement latéral y, vertical z, roulis θ).

Vecteur d'état : x = [y, z, θ, ẏ, ż, θ̇]. Deux rotors à ±L du centre produisent
les poussées f1 (gauche) et f2 (droite), limitées à [0, f_max] :

    F = f1 + f2                      (poussée totale, le long de l'axe du drone)
    M = (f2 - f1) L                  (moment de roulis)

    m ÿ = -F sin θ - c (ẏ - w_y)
    m z̈ =  F cos θ - m g - c (ż - w_z)
    I θ̈ =  M

Le vent est une vitesse d'air (w_y, w_z) ; la traînée est linéaire en vitesse relative.
Convention : θ > 0 incline la poussée vers -y.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

G = 9.81  # m/s²
STATE_NAMES = ("y", "z", "θ", "ẏ", "ż", "θ̇")


@dataclass(frozen=True)
class QuadParams:
    mass: float = 1.0  # kg
    arm: float = 0.2  # m, distance rotor-centre
    inertia: float = 0.01  # kg*m², moment d'inertie en roulis
    drag: float = 0.25  # N*s/m, traînée linéaire
    max_rotor_thrust: float = 9.81  # N par rotor : poussée/poids = 2

    @property
    def hover_thrust(self) -> float:
        return self.mass * G


def mix(F: float, M: float, p: QuadParams) -> tuple[float, float]:
    """(poussée totale, moment) -> poussées des rotors, saturées à [0, f_max]."""
    f1 = 0.5 * F - M / (2 * p.arm)
    f2 = 0.5 * F + M / (2 * p.arm)
    return (min(max(f1, 0.0), p.max_rotor_thrust), min(max(f2, 0.0), p.max_rotor_thrust))


def unmix(f1: float, f2: float, p: QuadParams) -> tuple[float, float]:
    return f1 + f2, (f2 - f1) * p.arm


def dynamics(x: np.ndarray, F: float, M: float, wind: tuple[float, float],
             p: QuadParams) -> np.ndarray:
    """Dérivée de l'état (modèle non linéaire complet)."""
    _, _, th, vy, vz, om = x
    ay = (-F * math.sin(th) - p.drag * (vy - wind[0])) / p.mass
    az = (F * math.cos(th) - p.drag * (vz - wind[1])) / p.mass - G
    return np.array([vy, vz, om, ay, az, M / p.inertia])


def linearize(p: QuadParams) -> tuple[np.ndarray, np.ndarray]:
    """Modèle linéaire autour du vol stationnaire (θ = 0, F = m g), entrées u = [δF, M].

    ÿ ~ -g θ - (c/m) ẏ,   z̈ ~ δF/m - (c/m) ż,   θ̈ = M / I
    """
    k = p.drag / p.mass
    A = np.zeros((6, 6))
    A[0:3, 3:6] = np.eye(3)
    A[3, 2] = -G
    A[3, 3] = -k
    A[4, 4] = -k
    B = np.zeros((6, 2))
    B[4, 0] = 1 / p.mass
    B[5, 1] = 1 / p.inertia
    return A, B
