"""Compare les trois contrôleurs sur chaque scénario.

Usage : python -m drone_control [--plot DOSSIER]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .controllers import LQR, CascadePID
from .model import QuadParams
from .simulation import SCENARIOS, metrics, simulate, step_metrics

COLORS = {"PID en cascade": "#e8833a", "LQR": "#2a6fdb", "LQI (LQR + intégrale)": "#2a9d8f"}
DT = 0.005


def run_all(params: QuadParams) -> dict:
    out = {}
    for name, make in SCENARIOS.items():
        sc = make()
        ctrls = [CascadePID(params, DT), LQR(params, DT), LQR(params, DT, integral=True)]
        out[name] = (sc, [simulate(params, c, sc, DT) for c in ctrls])
    return out


def plot(name: str, sc, results, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), constrained_layout=True)
    ref = results[0].ref
    axes[0].plot(results[0].t, ref[:, 0], "k--", lw=1, label="consigne")
    for r in results:
        c = COLORS[r.controller]
        axes[0].plot(r.t, r.x[:, 0], color=c, lw=1.8, label=r.controller)
        axes[1].plot(r.t, r.x[:, 1], color=c, lw=1.8)
        axes[2].plot(r.t, np.degrees(r.x[:, 2]), color=c, lw=1.8)
    axes[1].plot(results[0].t, ref[:, 1], "k--", lw=1)
    if np.any(results[0].wind):
        ax = axes[0].twinx()
        ax.fill_between(results[0].t, results[0].wind[:, 0], color="gray", alpha=0.15)
        ax.set_ylabel("vent [m/s]", color="gray")
    for ax, title in zip(axes, ("Position latérale y [m]", "Altitude z [m]",
                                "Inclinaison θ [°]"), strict=True):
        ax.set(title=title, xlabel="Temps [s]")
        ax.grid(alpha=0.3)
    axes[0].legend(loc="lower right", fontsize=8)
    fig.suptitle(f"{name} : {sc.description}", fontsize=11)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plot", metavar="DOSSIER", help="enregistre une figure par scénario")
    args = parser.parse_args(argv)

    for name, (sc, results) in run_all(QuadParams()).items():
        print(f"\n{name} — {sc.description}")
        keys = ("erreur max [m]", "erreur RMS [m]", "erreur finale [m]", "inclinaison max [°]")
        print(f"  {'':<24}" + "".join(f"{k:>22}" for k in keys))
        for r in results:
            m = metrics(r)
            line = "".join(f"{m[k]:>22.3f}" for k in keys)
            if name == "Échelon":
                sm = step_metrics(r, 0, 0.5, sc.reference(sc.duration)[0])
                line += (f"   dépassement {sm['dépassement [%]']:.1f} %, "
                         f"réponse {sm['temps de réponse 2 % [s]']:.2f} s")
            print(f"  {r.controller:<24}{line}")
        if args.plot:
            Path(args.plot).mkdir(parents=True, exist_ok=True)
            slug = {"Échelon": "step", "Vent constant": "wind", "Rafale": "gust",
                    "Cercle": "circle"}[name]
            plot(name, sc, results, Path(args.plot) / f"{slug}.png")


if __name__ == "__main__":
    main()
