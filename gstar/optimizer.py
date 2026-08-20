"""The optimizer discovered by SymEvo and reported as g-star."""

from mealpy.optimizer import Optimizer
import numpy as np


class GStar(Optimizer):
    """UPDATE_RULE: elite<0.05: t28=x*mask_adapt0.7 | middle<0.63: t25=mean*mask_adapt0.1 -> t26=hist*mask_adapt0.2 -> t23=t26+ -> t28=t23+ | bottom: t20=mean*U2.0 -> t23=t20+ -> t28=t23+"""

    def __init__(self, epoch: int = 10000, pop_size: int = 100, **kwargs) -> None:
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [5, 10000])
        self.set_parameters(["epoch", "pop_size"])
        self.sort_flag = False
        self.schedules = {
            'sched_4': {
                'type': 'linear_decay',
                'params': {
                    'initial': 0.6963216019499693,
                    'final': 0.1571580701350174,
                },
            },
            'sched_13': {
                'type': 'linear_decay',
                'params': {
                    'initial': 0.9017770780581789,
                    'final': 0.26946223181601875,
                },
            },
        }
        self.elite_threshold = 0.05000000
        self.middle_threshold = 0.63491017

    def _eval_schedule(self, schedule_config, epoch_ratio):
        if not schedule_config:
            return 1.0
        sched_type = schedule_config.get("type", "constant")
        params = schedule_config.get("params", {})
        t = float(np.clip(epoch_ratio, 0.0, 1.0))
        try:
            if sched_type == "constant":
                return float(params.get("value", 1.0))
            if sched_type == "linear_decay":
                initial = float(params.get("initial", 1.0))
                final = float(params.get("final", 0.5))
                return initial + (final - initial) * t
            if sched_type == "linear_growth":
                initial = float(params.get("initial", 0.5))
                final = float(params.get("final", 1.0))
                return initial + (final - initial) * t
            if sched_type == "exp_decay":
                initial = float(params.get("initial", 1.0))
                final = float(params.get("final", 0.1))
                rate = float(params.get("rate", 2.0))
                return final + (initial - final) * np.exp(-rate * t)
            if sched_type == "brownian":
                base = float(params.get("base", 1.0))
                variance = float(params.get("variance", 0.3))
                return base + self.generator.normal(0.0, variance)
            if sched_type == "sqrt_decay":
                initial = float(params.get("initial", 1.0))
                final = float(params.get("final", 0.5))
                return initial - (initial - final) * np.sqrt(t)
        except Exception:
            return 1.0
        return 1.0

    def initialize_variables(self):
        initial_pop = self.generate_population(self.pop_size)
        self.historical_pop = np.array([agent.solution for agent in initial_pop])

    def evolve(self, epoch):
        epoch_ratio = epoch / self.epoch

        if self.generator.random() < 0.2:
            self.historical_pop = np.array([agent.solution for agent in self.pop])
            idx_perm = self.generator.permutation(self.pop_size)
            self.historical_pop = self.historical_pop[idx_perm]

        fitness_values_start = np.array([agent.target.fitness for agent in self.pop])
        sorted_idxs = np.argsort(fitness_values_start)
        rank_percentiles = np.empty(self.pop_size, dtype=float)
        rank_percentiles[sorted_idxs] = np.arange(self.pop_size, dtype=float) / max(self.pop_size - 1, 1)
        max_fitness = np.max(fitness_values_start) + 1e-10

        for idx in range(self.pop_size):
            pop_solutions = np.array([agent.solution for agent in self.pop])
            fitness_values = np.array([agent.target.fitness for agent in self.pop])
            x = pop_solutions[idx]
            # Draw three distinct indices to preserve the reported random stream;
            # the active random-difference input uses the first two.
            rand_idxs = self.generator.choice(self.pop_size, 3, replace=False)
            r1 = pop_solutions[rand_idxs[0]]
            r2 = pop_solutions[rand_idxs[1]]

            top_k = min(5, self.pop_size)
            better_idx = sorted_idxs[self.generator.integers(0, top_k)]
            better_pop = pop_solutions[better_idx]

            scale_factor = fitness_values[idx] / max_fitness
            hist = self.historical_pop[idx]
            lb = self.problem.lb
            ub = self.problem.ub

            gbest = self.g_best.solution
            mean_pop = np.mean(pop_solutions, axis=0)
            worst_idx = np.argmax(fitness_values)
            worst_pop = pop_solutions[worst_idx]

            dir_to_best = gbest - x
            dir_to_better = better_pop - x
            dir_to_worse = worst_pop - x
            dir_to_mean = mean_pop - x
            dir_rand_diff = r1 - r2
            dir_hist = hist - x
            rank_percentile = float(rank_percentiles[idx])

            t = {}


            # RANK_CONDITIONED_UPDATE_RULE: compute candidate position
            if rank_percentile < self.elite_threshold:

                # ELITE_RULE: compute candidate position
                _adaptive_prob = self._eval_schedule(self.schedules['sched_4'], epoch_ratio)
                _adaptive_prob = _adaptive_prob * 0.7000
                _adaptive_prob = float(np.clip(_adaptive_prob, 0.0, 1.0))
                _mask = (self.generator.random(self.problem.n_dims) < _adaptive_prob).astype(float)
                t[28] = _mask * x
                candidate = t[28]
            elif rank_percentile < self.middle_threshold:

                # MIDDLE_RULE: compute candidate position
                _adaptive_prob = self._eval_schedule(self.schedules['sched_13'], epoch_ratio)
                _adaptive_prob = _adaptive_prob * 0.0500
                _adaptive_prob = float(np.clip(_adaptive_prob, 0.0, 1.0))
                _mask = (self.generator.random(self.problem.n_dims) < _adaptive_prob).astype(float)
                t[25] = _mask * dir_to_mean
                _adaptive_prob = self._eval_schedule(self.schedules['sched_13'], epoch_ratio)
                _adaptive_prob = _adaptive_prob * 0.2235
                _adaptive_prob = float(np.clip(_adaptive_prob, 0.0, 1.0))
                _mask = (self.generator.random(self.problem.n_dims) < _adaptive_prob).astype(float)
                t[26] = _mask * dir_hist
                t[23] = t.get(26, np.zeros_like(x)) + x
                t[28] = t.get(23, np.zeros_like(x)) + t.get(25, np.zeros_like(x))
                candidate = t[28]
            else:

                # BOTTOM_RULE: compute candidate position
                t[20] = self.generator.random() * 2.0000 * dir_to_mean
                t[23] = t.get(20, np.zeros_like(x)) + x
                t[28] = t.get(23, np.zeros_like(x)) + dir_rand_diff
                candidate = t[28]


            pos_new = np.clip(candidate, lb, ub)
            agent = self.generate_empty_agent(pos_new)
            agent.target = self.get_target(pos_new)
            if self.compare_target(agent.target, self.pop[idx].target, self.problem.minmax):
                self.pop[idx] = agent.copy()
                if self.compare_target(agent.target, self.g_best.target, self.problem.minmax):
                    self.g_best = agent.copy()
