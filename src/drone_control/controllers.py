"""Contrôleurs : PID en cascade, LQR et LQR avec action intégrale (LQI).

Chaque contrôleur reçoit l'état mesuré x et la consigne ref = [y, z, ẏ, ż] et
retourne (F, M) : poussée totale et moment. Il est appelé à période fixe ``dt``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import solve_continuous_are

from .model import G, QuadParams, linearize


@dataclass(frozen=True)
class PID:
    kp: float
    ki: float = 0.0
    kd: float = 0.0
    i_limit: float = 2.0  # anti-emballement : borne de l'intégrale


def integrate(i: float, e: float, dt: float, limit: float, band: float) -> float:
    """Intégration conditionnelle (anti-windup) : on n'intègre que près de la consigne.

    Loin de la consigne, l'intégrale accumulerait une erreur énorme pendant le transitoire,
    puis provoquerait un fort dépassement en se « vidant ». On la borne aussi à ±limit.
    """
    if abs(e) < band:
        i += e * dt
    return float(np.clip(i, -limit, limit))


@dataclass
class CascadePID:
    """Boucle externe (position -> accélération voulue) et boucle interne (roulis -> moment).

    Vertical : F = m (g + a_z) / cos θ.
    Latéral : comme ÿ ~ -g θ, l'angle voulu est θ* = -a_y / g, borné à ±θ_max.
    La boucle interne doit être nettement plus rapide que la boucle externe.
    """

    params: QuadParams
    dt: float
    y: PID = field(default_factory=lambda: PID(kp=4.0, ki=1.5, kd=3.5))
    z: PID = field(default_factory=lambda: PID(kp=6.0, ki=3.0, kd=4.0))
    theta: PID = field(default_factory=lambda: PID(kp=150.0, ki=0.0, kd=22.0))
    max_tilt_deg: float = 30.0
    integral_band: float = 0.5  # m : on n'intègre l'erreur de position qu'en dessous
    name: str = "PID en cascade"

    def __post_init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._iy = self._iz = self._ith = 0.0

    def __call__(self, x: np.ndarray, ref: np.ndarray) -> tuple[float, float]:
        y, z, th, vy, vz, om = x
        p = self.params
        ey, ez = ref[0] - y, ref[1] - z
        self._iy = integrate(self._iy, ey, self.dt, self.y.i_limit, self.integral_band)
        self._iz = integrate(self._iz, ez, self.dt, self.z.i_limit, self.integral_band)
        ay = self.y.kp * ey + self.y.ki * self._iy + self.y.kd * (ref[2] - vy)
        az = self.z.kp * ez + self.z.ki * self._iz + self.z.kd * (ref[3] - vz)

        tmax = math.radians(self.max_tilt_deg)
        th_ref = float(np.clip(-ay / G, -tmax, tmax))
        eth = th_ref - th
        self._ith = float(np.clip(self._ith + eth * self.dt, -self.theta.i_limit,
                                  self.theta.i_limit))
        alpha = self.theta.kp * eth + self.theta.ki * self._ith - self.theta.kd * om

        F = p.mass * (G + az) / max(math.cos(th), 0.5)
        return F, p.inertia * alpha


def lqr_gain(A: np.ndarray, B: np.ndarray, Q: np.ndarray, R: np.ndarray) -> tuple[np.ndarray,
                                                                                  np.ndarray]:
    """Gain optimal K = R⁻¹ Bᵀ P, où P résout l'équation de Riccati algébrique continue
    Aᵀ P + P A - P B R⁻¹ Bᵀ P + Q = 0. Minimise ∫ (xᵀ Q x + uᵀ R u) dt."""
    P = solve_continuous_are(A, B, Q, R)
    return np.linalg.solve(R, B.T @ P), P


DEFAULT_Q = (10.0, 10.0, 1.0, 1.0, 1.0, 0.1)  # poids sur y, z, θ, ẏ, ż, θ̇
DEFAULT_R = (0.1, 1.0)  # poids sur δF et M
DEFAULT_QI = (4.0, 4.0)  # poids sur ∫e_y et ∫e_z (LQI)


@dataclass
class LQR:
    """Retour d'état linéaire quadratique autour du vol stationnaire : u = u₀ - K (x - x_ref).

    Avec ``integral=True`` (LQI), l'état est augmenté des intégrales des erreurs de
    position, ce qui annule l'erreur statique sous une perturbation constante (vent).

    Le gain est calculé sur le modèle linéarisé : loin du vol stationnaire, il demanderait
    des inclinaisons irréalistes. L'erreur de position est donc saturée à ±``max_position_error``
    (le drone « voit » la consigne au plus à cette distance), comme le fait en pratique
    une génération de trajectoire.
    """

    params: QuadParams
    dt: float
    q: tuple[float, ...] = DEFAULT_Q
    r: tuple[float, ...] = DEFAULT_R
    integral: bool = False
    qi: tuple[float, float] = DEFAULT_QI
    i_limit: float = 2.0
    integral_band: float = 0.5  # m
    max_position_error: float = 1.0  # m
    name: str = ""

    def __post_init__(self) -> None:
        A, B = linearize(self.params)
        Q, R = np.diag(self.q), np.diag(self.r)
        if self.integral:
            C = np.zeros((2, 6))
            C[0, 0] = C[1, 1] = 1.0
            A = np.block([[A, np.zeros((6, 2))], [C, np.zeros((2, 2))]])
            B = np.vstack([B, np.zeros((2, 2))])
            Q = np.diag([*self.q, *self.qi])
        self.A, self.B = A, B
        self.K, self.P = lqr_gain(A, B, Q, R)
        self.name = self.name or ("LQI (LQR + intégrale)" if self.integral else "LQR")
        self.reset()

    def reset(self) -> None:
        self._i = np.zeros(2)

    def closed_loop_poles(self) -> np.ndarray:
        return np.linalg.eigvals(self.A - self.B @ self.K)

    def __call__(self, x: np.ndarray, ref: np.ndarray) -> tuple[float, float]:
        x_ref = np.array([ref[0], ref[1], 0.0, ref[2], ref[3], 0.0])
        e = x - x_ref
        e[:2] = np.clip(e[:2], -self.max_position_error, self.max_position_error)
        if self.integral:
            self._i = np.array([integrate(self._i[j], e[j], self.dt, self.i_limit,
                                          self.integral_band) for j in range(2)])
            e = np.concatenate([e, self._i])
        dF, M = -self.K @ e
        return self.params.hover_thrust + float(dF), float(M)
