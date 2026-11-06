"""Quadrirotor plan : PID en cascade, LQR et LQI comparés sous perturbations."""

from .controllers import LQR, PID, CascadePID, lqr_gain
from .model import QuadParams, dynamics, linearize, mix
from .simulation import SCENARIOS, Result, Scenario, metrics, simulate, step_metrics

__all__ = [
    "LQR",
    "PID",
    "SCENARIOS",
    "CascadePID",
    "QuadParams",
    "Result",
    "Scenario",
    "dynamics",
    "linearize",
    "lqr_gain",
    "metrics",
    "mix",
    "simulate",
    "step_metrics",
]
__version__ = "0.1.0"
