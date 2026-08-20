"""Direct CEC2017 proxy evaluation used by SymEvo discovery."""

from __future__ import annotations

import ctypes
import os
from typing import Dict, Sequence

import numpy as np

from .benchmark_paths import CEC2017REAL_CODE_DIR, find_cec2017real_lib
from .genome import SymEvoGenome
from .vm import SymEvoVM


_CEC2017_OPTIMUM = {f"F{i}": float(i * 100) for i in range(1, 31)}


def _load_cec2017real_func():
    lib_path = find_cec2017real_lib()
    if lib_path is None:
        raise RuntimeError(
            f"CEC2017Real library not found under {CEC2017REAL_CODE_DIR}"
        )
    lib = ctypes.CDLL(str(lib_path))
    func = lib.cec17_test_func
    func.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    func.restype = None
    return func


class CEC2017RealObjective:
    """One function from the vendored CEC2017Real implementation."""

    def __init__(self, func_num: int, dim: int):
        self.func_num = int(func_num)
        self.dim = int(dim)
        self.lb = np.full(self.dim, -100.0)
        self.ub = np.full(self.dim, 100.0)
        self._func = _load_cec2017real_func()

    def evaluate(self, solution) -> float:
        x_arr = np.asarray(solution, dtype=float).reshape(-1)
        if x_arr.size != self.dim:
            raise ValueError(f"Expected {self.dim} variables, got {x_arr.size}")

        old_cwd = os.getcwd()
        try:
            os.chdir(CEC2017REAL_CODE_DIR)
            x_ptr = (ctypes.c_double * self.dim)(*x_arr)
            f_ptr = (ctypes.c_double * 1)()
            self._func(x_ptr, f_ptr, self.dim, 1, self.func_num)
            return float(f_ptr[0])
        finally:
            os.chdir(old_cwd)


def _load_proxy_functions(func_ids: Sequence[int], dim: int) -> list[Dict]:
    benchmarks = []
    for func_id in func_ids:
        if int(func_id) == 2:
            raise ValueError("CEC2017 F2 is excluded from the benchmark protocol")
        objective = CEC2017RealObjective(int(func_id), dim)
        benchmarks.append(
            {
                "id": int(func_id),
                "name": f"F{int(func_id)}",
                "func": objective.evaluate,
                "lb": objective.lb,
                "ub": objective.ub,
                "optimum": float(int(func_id) * 100),
            }
        )
    if not benchmarks:
        raise ValueError("At least one proxy function is required")
    return benchmarks


def _build_context(pop, fitness, i, gbest, hist_pop, sorted_idxs, max_fitness,
                   dim, gen, max_gen, lb, ub) -> Dict:
    pop_size = len(pop)
    # Draw three distinct indices to preserve the reported discovery stream;
    # the active random-difference input uses the first two.
    idxs = np.random.choice(pop_size, 3, replace=False)
    better_idx = sorted_idxs[np.random.randint(0, min(5, pop_size))]
    return {
        "current_pos": pop[i],
        "gbest": gbest,
        "rand1": pop[idxs[0]],
        "rand2": pop[idxs[1]],
        "mean_pop": np.mean(pop, axis=0),
        "worst_pop": pop[np.argmax(fitness)],
        "hist_pop": hist_pop[i],
        "better_pop": pop[better_idx],
        "scale_factor": fitness[i] / max_fitness,
        "lb": lb,
        "ub": ub,
        "epoch_ratio": gen / max_gen,
        "dim": dim,
        "search_range": ub - lb,
    }


def run_genome_on_function(genome, vm, func, lb, ub, pop_size, max_gen, seed=None):
    """Execute one symbolic optimizer on one objective function."""
    caller_rng_state = np.random.get_state()
    if seed is not None:
        np.random.seed(seed % (2 ** 31))

    dim = len(lb)
    pop = lb + np.random.rand(pop_size, dim) * (ub - lb)
    fitness = np.empty(pop_size, dtype=float)
    gbest = pop[0].copy()
    gbest_fit = float("inf")
    improvements = 0
    nan_count = 0

    for i in range(pop_size):
        fit = float(func(pop[i]))
        fitness[i] = fit
        if np.isfinite(fit) and fit < gbest_fit:
            gbest = pop[i].copy()
            gbest_fit = fit
    hist_pop = pop.copy()

    for gen in range(max_gen):
        if np.random.random() < 0.2:
            hist_pop = pop.copy()
            np.random.shuffle(hist_pop)
        sorted_idxs = np.argsort(fitness)
        rank_percentiles = np.empty(pop_size, dtype=float)
        rank_percentiles[sorted_idxs] = (
            np.arange(pop_size, dtype=float) / max(pop_size - 1, 1)
        )
        max_fitness = np.max(fitness) + 1e-10

        for i in range(pop_size):
            context = _build_context(
                pop, fitness, i, gbest, hist_pop, sorted_idxs,
                max_fitness, dim, gen, max_gen, lb, ub,
            )
            context["rank_percentile"] = float(rank_percentiles[i])
            try:
                candidate = vm.execute(genome, context)
                if not np.isfinite(candidate).all():
                    nan_count += 1
                    continue
                new_pos = np.clip(candidate, lb, ub)
                new_fit = func(new_pos)
                if np.isfinite(new_fit) and new_fit < fitness[i]:
                    pop[i] = new_pos
                    fitness[i] = new_fit
                    improvements += 1
                    if new_fit < gbest_fit:
                        gbest = new_pos.copy()
                        gbest_fit = new_fit
            except Exception:
                nan_count += 1

    np.random.set_state(caller_rng_state)
    return gbest_fit, improvements, nan_count


class ProxyEvaluator:
    """Evaluate every candidate directly on the six manuscript proxy functions."""

    fitness_metric = "equal_weight_mean_plus_0.5std_log10_1p_median_error"

    def __init__(self, func_ids: Sequence[int], dim: int, pop_size: int,
                 max_gen: int, n_seeds: int, balance_weight: float = 0.5):
        self.func_ids = tuple(int(func_id) for func_id in func_ids)
        self.dim = int(dim)
        self.pop_size = int(pop_size)
        self.max_gen = int(max_gen)
        self.n_seeds = int(n_seeds)
        self.balance_weight = float(balance_weight)
        self.vm = SymEvoVM()
        self.benchmarks = _load_proxy_functions(self.func_ids, self.dim)

    def describe(self) -> str:
        return (
            f"direct F{list(self.func_ids)}, D={self.dim}, population={self.pop_size}, "
            f"generations={self.max_gen}, common_seeds={self.n_seeds}"
        )

    def evaluate(self, genome: SymEvoGenome, seed: int = 32) -> Dict:
        all_fits = {benchmark["name"]: [] for benchmark in self.benchmarks}
        nan_threshold = self.pop_size * self.max_gen * 0.8

        for seed_index in range(self.n_seeds):
            run_seed = int(seed) + seed_index * 1000
            for benchmark in self.benchmarks:
                fit, improvements, nan_count = run_genome_on_function(
                    genome,
                    self.vm,
                    benchmark["func"],
                    benchmark["lb"],
                    benchmark["ub"],
                    self.pop_size,
                    self.max_gen,
                    seed=run_seed,
                )
                if nan_count > nan_threshold:
                    return {
                        "valid": False,
                        "fitness": float("inf"),
                        "fitness_metric": self.fitness_metric,
                        "failure_reason": "excess_nonfinite_steps",
                        "function": benchmark["name"],
                    }
                if improvements == 0:
                    return {
                        "valid": False,
                        "fitness": float("inf"),
                        "fitness_metric": self.fitness_metric,
                        "failure_reason": "no_improvement",
                        "function": benchmark["name"],
                    }
                all_fits[benchmark["name"]].append(float(fit))

        per_function = {}
        per_function_error = {}
        per_function_log_error = {}
        raw_errors = []
        log_errors = []

        for benchmark in self.benchmarks:
            raw = float(np.median(all_fits[benchmark["name"]]))
            if not np.isfinite(raw):
                return {
                    "valid": False,
                    "fitness": float("inf"),
                    "fitness_metric": self.fitness_metric,
                    "failure_reason": "nonfinite_fitness",
                    "function": benchmark["name"],
                }
            error = max(0.0, raw - benchmark["optimum"])
            log_error = float(np.log10(1.0 + error))
            per_function[benchmark["name"]] = raw
            per_function_error[benchmark["name"]] = error
            per_function_log_error[benchmark["name"]] = log_error
            raw_errors.append(error)
            log_errors.append(log_error)

        log_array = np.asarray(log_errors, dtype=float)
        log_mean = float(np.mean(log_array))
        log_std = float(np.std(log_array))
        fitness = log_mean + self.balance_weight * log_std

        return {
            "valid": True,
            "fitness": fitness,
            "fitness_metric": self.fitness_metric,
            "log_error_mean": log_mean,
            "log_error_std": log_std,
            "raw_error_fitness": float(np.mean(raw_errors)),
            "per_function": per_function,
            "per_function_error": per_function_error,
            "per_function_log_error": per_function_log_error,
        }
