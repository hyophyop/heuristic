"""Small adaptive search. Run as python3 -m examples.formula.search runs/search."""

import argparse
from pathlib import Path

from solver_discovery.experiment import experiment, init


def discover(root):
    task = Path(__file__).parent
    initial = init(task, root, budget=10, timeout=5, memory_mb=128, seed=42)
    if initial["status"] != "ok":
        raise RuntimeError(initial["error"])
    with experiment(root) as exp:
        winner = initial
        # Start with a linear prior. Compare structures before refining the scale.
        for term in ("x**2", "x * abs(x)", "abs(x)"):
            row = exp.trial(f"def solve(x):\n    return 2*x + 0.25*{term}\n",
                            f"add {term} to the linear baseline", 0)
            if row["status"] == "ok" and row["mean"] < winner["mean"]:
                winner, best_term = row, term
        if winner["id"] == 0:
            return winner
        parent = winner["id"]
        for scale in (0.125, 0.375, 0.5, 0.625, 0.75, 1.0):
            row = exp.trial(f"def solve(x):\n    return 2*x + {scale}*{best_term}\n",
                            f"keep {best_term}, adjust scale to {scale}", parent)
            if row["status"] == "ok" and row["mean"] < winner["mean"]:
                winner = row
        return winner


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    best = discover(args.run)
    print(f"Best development trial: {best['id']} (MAE={best['mean']:.3g})")
    print("Inspect the trial before freezing. Holdout remains unused.")
