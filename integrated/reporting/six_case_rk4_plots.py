"""Plot a saved six-case RK4 CADRE solution."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_result(source: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    with np.load(source, allow_pickle=False) as saved:
        data = {key: saved[key].copy() for key in saved.files}
    if not bool(data["converged"]):
        raise ValueError("The saved solution is not marked converged")

    hours = data["t"] / 3600
    for case in range(6):
        prefix = f"pt{case}."
        fig, axes = plt.subplots(4, 1, figsize=(10, 10), sharex=True, constrained_layout=True)
        plots = (
            ("SOC", "Battery state of charge", "SOC"),
            ("P_comm", "Communication power [W]", "Power"),
            ("I_bat", "Battery current [A]", "Current"),
            ("data_t", "Downloaded data [CADRE units]", "Cumulative data"),
        )
        for axis, (key, ylabel, title) in zip(axes, plots):
            axis.plot(hours, data[prefix + key], color="#0866b2")
            axis.set(title=title, ylabel=ylabel, xlim=(0, 12))
            axis.grid(alpha=0.2)
        for bound in (0.2, 1.0):
            axes[0].axhline(bound, color="#b04238", linestyle=":", linewidth=1)
        for bound in (-10, 5):
            axes[2].axhline(bound, color="#b04238", linestyle=":", linewidth=1)
        axes[-1].set_xlabel("Time [hours]")
        fig.suptitle(f"Case {case} · {float(data[prefix + 'data']) / 1000:.2f} Gb")
        fig.savefig(output / f"case_{case}.png", dpi=180)
        plt.close(fig)

    fig, axes = plt.subplots(3, 2, figsize=(12, 9), sharex=True, constrained_layout=True)
    for case, axis in enumerate(axes.flat):
        axis.plot(hours, data[f"pt{case}.SOC"], color="#0866b2")
        for bound in (0.2, 1.0):
            axis.axhline(bound, color="#b04238", linestyle=":", linewidth=1)
        axis.set(title=f"Case {case} · {float(data[f'pt{case}.data']) / 1000:.2f} Gb",
                 ylabel="Battery state of charge", xlim=(0, 12), ylim=(0, 1.05))
        axis.grid(alpha=0.2)
    for axis in axes[-1]:
        axis.set_xlabel("Time [hours]")
    fig.suptitle("Converged six-case RK4 CADRE result")
    fig.savefig(output / "overview.png", dpi=180)
    plt.close(fig)

    iterations = np.arange(len(data["hist_nlp_error"]))
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    for axis, key, title in zip(
        axes.flat,
        ("hist_nlp_error", "hist_inf_pr", "hist_inf_du", "hist_compl"),
        ("NLP error", "Constraint violation", "Dual infeasibility", "Complementarity"),
    ):
        axis.semilogy(iterations, np.maximum(data[key], np.finfo(float).tiny), color="#0866b2")
        axis.set(title=title, xlabel="Continuation iteration", ylabel="Residual")
        axis.grid(alpha=0.2)
    fig.suptitle("Six-case RK4 solver convergence")
    fig.savefig(output / "convergence.png", dpi=180)
    plt.close(fig)

    summary = {
        "converged": True,
        "continuation_steps": len(iterations) - 1,
        "total_data": float(data["total_data"]),
        "annualized_data_Gb": float(data["total_data"]) / 6 * 730 / 1000,
        "per_case_data": [float(data[f"pt{i}.data"]) for i in range(6)],
        "final_nlp_error": float(data["hist_nlp_error"][-1]),
        "final_constraint_violation": float(data["hist_inf_pr"][-1]),
        "final_dual_infeasibility": float(data["hist_inf_du"][-1]),
        "final_complementarity": float(data["hist_compl"][-1]),
        "source_result": str(source.resolve()),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot_result(args.source, args.output)


if __name__ == "__main__":
    main()
