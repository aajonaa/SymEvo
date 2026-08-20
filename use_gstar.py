"""Minimize a sphere function with the released SymEvo optimizer."""

from __future__ import annotations

import numpy as np
from mealpy import FloatVar

from gstar import GStar


def sphere(solution: np.ndarray) -> float:
    return float(np.sum(np.square(solution)))


def main() -> None:
    dimension = 5
    problem = {
        "obj_func": sphere,
        "bounds": FloatVar(
            lb=(-5.0,) * dimension,
            ub=(5.0,) * dimension,
            name="x",
        ),
        "minmax": "min",
        "log_to": None,
    }
    model = GStar(epoch=20, pop_size=10)
    best = model.solve(problem, seed=32)
    print(f"best_fitness={best.target.fitness:.12g}")
    print(f"best_solution={best.solution.tolist()}")


if __name__ == "__main__":
    main()
