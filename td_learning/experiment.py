"""Compare TD accuracy with and without transition noise."""

import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .corridor import Corridor
from .evaluation import evaluate_td, exact_values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=32)
    parser.add_argument("--episodes", type=int, default=800)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.runs < 1 or args.episodes < 1 or args.seed < 0:
        parser.error("Use positive run and episode counts and a nonnegative seed.")

    alpha, gamma, right_probability = 0.05, 0.95, 0.60
    checkpoints = np.unique(np.linspace(0, args.episodes, 41, dtype=int))
    streams = iter(np.random.SeedSequence(args.seed).spawn(2 * args.runs))
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    fig, (learning_ax, value_ax) = plt.subplots(1, 2, figsize=(11, 4.35), layout="constrained")
    fig.suptitle("TD(0) policy evaluation in a stochastic corridor", fontsize=15, weight="bold")

    with (output / "learning_curve.csv").open("w", newline="") as curves, (
        output / "state_values.csv"
    ).open("w", newline="") as values:
        curve_writer = csv.writer(curves)
        curve_writer.writerow(["slip", "episodes", "mean_run_rmse", "p10_run_rmse", "p90_run_rmse"])
        value_writer = csv.writer(values)
        value_writer.writerow(["slip", "state", "mean_final_td_value", "exact_value"])
        for slip, color in [(0.0, "#007781"), (0.2, "#9e401d")]:
            env = Corridor(slip=slip)
            reference = exact_values(env, right_probability, gamma)[1:-1]
            histories = np.stack([
                evaluate_td(env, right_probability, gamma, alpha, checkpoints,
                            np.random.default_rng(next(streams)))[:, 1:-1]
                for _ in range(args.runs)
            ])
            rmse_by_run = np.sqrt(np.mean((histories - reference) ** 2, axis=2))
            mean_rmse = rmse_by_run.mean(axis=0)
            p10, p90 = np.percentile(rmse_by_run, [10, 90], axis=0)
            final_mean = histories[:, -1].mean(axis=0)
            states = np.arange(1, env.n_states - 1)
            label = f"{slip:.0%} slip"

            curve_writer.writerows(zip(
                [slip] * len(checkpoints), checkpoints, mean_rmse, p10, p90
            ))
            value_writer.writerows(zip([slip] * len(states), states, final_mean, reference))
            learning_ax.plot(checkpoints, mean_rmse, color=color, label=label)
            learning_ax.fill_between(checkpoints, p10, p90, color=color, alpha=0.15)
            value_ax.plot(states, reference, color=color, linewidth=2, label=f"{label} · exact")
            value_ax.plot(states, final_mean, "o", color=color, markersize=5, label=f"{label} · TD")
            print(f"{label}: mean per-run RMSE {mean_rmse[0]:.4f} → {mean_rmse[-1]:.4f}")

    learning_ax.set(title="Learning across episodes", xlabel="Episodes completed", ylabel="Value RMSE")
    value_ax.set(title=f"Final estimates after {args.episodes:,} episodes",
                 xlabel="Corridor state", ylabel="Expected discounted return", xticks=states)
    for ax in (learning_ax, value_ax):
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=9, loc="best")
    fig.savefig(output / "td_benchmark.png", dpi=150, facecolor="white")
    plt.close(fig)
    print(f"Wrote two CSV files and the benchmark plot to {output}/")


if __name__ == "__main__":
    main()
