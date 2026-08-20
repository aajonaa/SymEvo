"""Manuscript-faithful parallel island discovery for SymEvo."""

import copy
import json
import os
import random
import sys
import time
from dataclasses import asdict
from datetime import datetime
from multiprocessing import Manager, Process, Queue
from queue import Empty
from typing import Dict

import numpy as np

from .config import SymEvoConfig
from .dead_code import DeadCodeStats, should_evaluate, simplify_genome
from .evaluator import ProxyEvaluator
from .generator import SymEvoGenerator
from .provenance import (
    assert_fresh_individual,
    clone_genome,
    genome_fingerprint,
    phenotype_fingerprint,
)
from .vm import SymEvoVM

# ---------------------------------------------------------------------------
# Evolution track helpers
# ---------------------------------------------------------------------------

def _append_track_event(path: str, event: dict):
    """Append one JSON event line to the evolution track file (JSONL format)."""
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(event, default=_json_default) + "\n")
    except Exception:
        pass


def _json_default(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return str(obj)


def _genome_to_dict(genome):
    def _serialize_rule(rule):
        return [
            [int(item) if isinstance(item, (np.integer, int)) else item for item in instr]
            for instr in rule
        ]

    return {
        'schedules': copy.deepcopy(getattr(genome, 'schedules', {})),
        'elite_rule': _serialize_rule(genome.elite_rule),
        'middle_rule': _serialize_rule(genome.middle_rule),
        'bottom_rule': _serialize_rule(genome.bottom_rule),
        'elite_threshold': float(genome.elite_threshold),
        'middle_threshold': float(genome.middle_threshold),
    }


def _save_genome_json(path: str, genome, metadata: Dict = None):
    payload = {
        'genome': _genome_to_dict(genome),
        'metadata': metadata or {},
    }
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2, default=_json_default)


_CEC2017_OPTIMUM = {f"F{i}": float(i * 100) for i in range(1, 31)}


def _base_cec_name(name: str) -> str:
    return str(name).split("_", 1)[0]


def _proxy_error_map(per_function: Dict) -> Dict:
    """Convert raw CEC2017 fitness values to function errors."""
    errors = {}
    for name, raw in (per_function or {}).items():
        try:
            errors[name] = max(0.0, float(raw) - _CEC2017_OPTIMUM.get(_base_cec_name(name), 0.0))
        except (TypeError, ValueError):
            errors[name] = float("inf")
    return errors


def _format_error_values(errors: Dict, label: str = "raw_err") -> str:
    if not errors:
        return ""
    return f" | {label} " + " ".join(
        f"{name}={float(value):.3e}" for name, value in sorted(errors.items())
    )


def _format_log_errors(log_errors: Dict) -> str:
    if not log_errors:
        return ""
    return " | log_err " + " ".join(
        f"{name}={float(value):.3f}" for name, value in sorted(log_errors.items())
    )











def _make_individual(genome, fitness, per_function=None, from_island=None,
                     eval_seed=None, per_function_error=None,
                     proxy_result=None, per_function_log_error=None,
                     raw_error_fitness=None, fitness_metric=None):
    owned_genome = clone_genome(genome)
    individual = {
        'genome': owned_genome,
        'genome_hash': genome_fingerprint(owned_genome),
        'phenotype_hash': phenotype_fingerprint(owned_genome),
        'fitness': fitness,
        'per_function': per_function or {},
        'per_function_error': per_function_error or _proxy_error_map(per_function or {}),
    }
    if from_island is not None:
        individual['from_island'] = from_island
    if eval_seed is not None:
        individual['eval_seed'] = int(eval_seed)
    if proxy_result is not None:
        individual['fitness_metric'] = proxy_result.get('fitness_metric')
        individual['raw_error_fitness'] = proxy_result.get('raw_error_fitness')
        individual['per_function_log_error'] = copy.deepcopy(
            proxy_result.get('per_function_log_error', {})
        )
    else:
        if fitness_metric is not None:
            individual['fitness_metric'] = fitness_metric
        if raw_error_fitness is not None:
            individual['raw_error_fitness'] = raw_error_fitness
        if per_function_log_error is not None:
            individual['per_function_log_error'] = copy.deepcopy(per_function_log_error)
    return individual


def _snapshot_individual(individual):
    """Take an owned snapshot without dropping evaluation provenance."""
    snapshot = copy.deepcopy(individual)
    snapshot['genome'] = clone_genome(individual['genome'])
    snapshot['genome_hash'] = genome_fingerprint(snapshot['genome'])
    snapshot['phenotype_hash'] = phenotype_fingerprint(snapshot['genome'])
    assert_fresh_individual(snapshot)
    return snapshot


def _proxy_eval_seed(config: SymEvoConfig) -> int:
    """Use the common random numbers specified by the manuscript."""
    return int(config.proxy_common_seed)


def _deduplicate_candidates(candidates, score_key='proxy_fitness'):
    """Keep one immutable representative per executable genome."""
    unique = {}
    for candidate in candidates:
        genome_hash = candidate.get('genome_hash') or genome_fingerprint(candidate['genome'])
        phenotype_hash = (
            candidate.get('phenotype_hash') or phenotype_fingerprint(candidate['genome'])
        )
        candidate['genome_hash'] = genome_hash
        candidate['phenotype_hash'] = phenotype_hash
        existing = unique.get(phenotype_hash)
        if existing is None or float(candidate.get(score_key, float('inf'))) < float(
            existing.get(score_key, float('inf'))
        ):
            unique[phenotype_hash] = candidate
    return list(unique.values())


def _should_replace_worst(population, candidate_fitness: float) -> bool:
    """Return whether a candidate improves the local worst program."""
    if not population:
        return True
    return candidate_fitness < population[-1]['fitness']


def _cosine(a, b) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom <= 1e-12:
        return 0.0
    return float(np.clip(np.dot(a, b) / denom, -1.0, 1.0))


def _make_behavior_probes(dim: int, seed: int, n_probes: int):
    rng = np.random.default_rng(seed)
    probes = []
    lb = np.full(dim, -100.0)
    ub = np.full(dim, 100.0)
    for idx in range(n_probes):
        x = rng.uniform(-80.0, 80.0, dim)
        better = x + rng.normal(0.0, 20.0, dim)
        mean = x + rng.normal(0.0, 35.0, dim)
        gbest = x + rng.normal(0.0, 15.0, dim)
        worst = x - rng.normal(0.0, 25.0, dim)
        hist = x + rng.normal(0.0, 30.0, dim)
        r1 = rng.uniform(-100.0, 100.0, dim)
        r2 = rng.uniform(-100.0, 100.0, dim)
        # Preserve the reported probe stream; only the first two random points
        # form the active random-difference input.
        rng.uniform(-100.0, 100.0, dim)
        probes.append({
            'current_pos': np.clip(x, lb, ub),
            'gbest': np.clip(gbest, lb, ub),
            'rand1': r1,
            'rand2': r2,
            'mean_pop': np.clip(mean, lb, ub),
            'worst_pop': np.clip(worst, lb, ub),
            'hist_pop': np.clip(hist, lb, ub),
            'better_pop': np.clip(better, lb, ub),
            'scale_factor': 0.2 + 0.1 * (idx % 7),
            'lb': lb,
            'ub': ub,
            'epoch_ratio': 0.5,
            'rank_percentile': 0.5,
            'dim': dim,
            'search_range': ub - lb,
        })
    return probes


def _behavior_descriptor(genome, vm, probes, seed: int):
    """Describe rank-specific behavior at early, middle, and late time."""
    old_state = np.random.get_state()
    try:
        descriptor = []
        rank_points = (0.1, 0.5, 0.9)
        time_points = (0.05, 0.5, 0.95)
        for rank_idx, rank in enumerate(rank_points):
            for time_idx, epoch_ratio in enumerate(time_points):
                metrics = []
                for probe_idx, probe in enumerate(probes):
                    np.random.seed(
                        (seed + probe_idx * 9973 + rank_idx * 100003 + time_idx * 1000003)
                        % (2 ** 31)
                    )
                    ctx = copy.deepcopy(probe)
                    ctx['rank_percentile'] = rank
                    ctx['epoch_ratio'] = epoch_ratio
                    candidate = vm.execute(genome, ctx)
                    if not np.isfinite(candidate).all():
                        return None
                    x = probe['current_pos']
                    step = candidate - x
                    d_better = probe['better_pop'] - x
                    d_mean = probe['mean_pop'] - x
                    d_diff = probe['rand1'] - probe['rand2']
                    metrics.append((
                        _cosine(step, d_better),
                        _cosine(step, d_mean),
                        _cosine(step, d_diff),
                        float(np.linalg.norm(step) / (np.linalg.norm(probe['search_range']) + 1e-12)),
                        float(np.mean(np.abs(step) < 1e-12)),
                    ))
                descriptor.extend(np.mean(np.asarray(metrics, dtype=float), axis=0).tolist())
        return np.asarray(descriptor, dtype=float)
    finally:
        np.random.set_state(old_state)


def _behavior_cell(desc):
    if desc is None:
        return None
    if len(desc) % 5 != 0:
        return None
    cell = []
    for offset in range(0, len(desc), 5):
        cell.extend([
            int(np.digitize(desc[offset], [-0.5, 0.0, 0.5])),
            int(np.digitize(desc[offset + 1], [-0.5, 0.0, 0.5])),
            int(np.digitize(desc[offset + 2], [-0.5, 0.0, 0.5])),
            int(np.digitize(desc[offset + 3], [0.01, 0.03, 0.06, 0.1])),
            int(np.digitize(desc[offset + 4], [0.25, 0.5, 0.75])),
        ])
    return tuple(cell)


def _archive_update(archive, genome, fitness, per_function, desc, config):
    cell = _behavior_cell(desc)
    if cell is None:
        return False
    existing = archive.get(cell)
    if existing is None or fitness < existing['fitness']:
        archive[cell] = {
            'genome': copy.deepcopy(genome),
            'genome_hash': genome_fingerprint(genome),
            'phenotype_hash': phenotype_fingerprint(genome),
            'fitness': float(fitness),
            'per_function': copy.deepcopy(per_function or {}),
            'descriptor': np.array(desc, dtype=float),
        }
        if len(archive) > config.qd_archive_max:
            worst_cell = max(archive, key=lambda k: archive[k]['fitness'])
            del archive[worst_cell]
        return True
    return False


def _archive_parent(archive, current_desc):
    if not archive:
        return None
    entries = list(archive.values())
    if current_desc is None:
        weights = np.array([1.0 / (1.0 + e['fitness']) for e in entries], dtype=float)
    else:
        distances = np.array([
            np.linalg.norm(e['descriptor'] - current_desc) for e in entries
        ], dtype=float)
        quality = np.array([1.0 / (1.0 + max(e['fitness'], 0.0)) for e in entries], dtype=float)
        weights = (distances + 1e-6) * (quality + 1e-12)
    if not np.isfinite(weights).all() or weights.sum() <= 0:
        return random.choice(entries)
    probs = weights / weights.sum()
    return entries[int(np.random.choice(len(entries), p=probs))]


def _make_qd_child(generator, archive, elite_genome, current_desc, config):
    parent_entry = _archive_parent(archive, current_desc)
    if parent_entry is None:
        child = generator.generate_random_genome()
    elif elite_genome is not None and random.random() < 0.7:
        child = generator.crossover(parent_entry['genome'], elite_genome)
    else:
        child = copy.deepcopy(parent_entry['genome'])
    for _ in range(max(1, config.qd_mutation_steps)):
        child = generator.mutate(child)
    return child


def island_worker(island_id: int, config: SymEvoConfig,
                  result_queue: Queue, seed: int,
                  shared_elite_pool=None, track_path: str = None):
    """Single island worker — discover algorithms via proxy-guided evolution."""
    # Ensure imports work in subprocess
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    random.seed(seed + island_id)
    np.random.seed(seed + island_id)

    generator = SymEvoGenerator()
    proxy_eval = ProxyEvaluator(
        func_ids=config.proxy_funcs,
        dim=config.proxy_dim,
        pop_size=config.proxy_pop_size,
        max_gen=config.proxy_max_gen,
        n_seeds=config.proxy_n_seeds,
        balance_weight=config.proxy_balance_weight,
    )
    promotion_eval = ProxyEvaluator(
        func_ids=config.proxy_funcs,
        dim=config.proxy_dim,
        pop_size=config.proxy_pop_size,
        max_gen=config.promotion_max_gen,
        n_seeds=config.promotion_n_seeds,
        balance_weight=config.proxy_balance_weight,
    )
    promotion_archive = []
    promoted_hashes = set()
    promotion_attempts = 0
    promotion_valid = 0
    func_names = [benchmark['name'] for benchmark in proxy_eval.benchmarks]
    result_queue.put({'type': 'log', 'island_id': island_id,
                      'message': f"Proxy evaluation: {proxy_eval.describe()}"})
    result_queue.put({'type': 'log', 'island_id': island_id,
                      'message': (
                          "Long-horizon promotion "
                          f"interval={config.promotion_interval} top_k={config.promotion_top_k} "
                          f"max_gen={config.promotion_max_gen} seeds={config.promotion_n_seeds} "
                          f"archive={config.promotion_archive_max} "
                          f"parent_p={config.promotion_parent_prob:g}"
                      )})
    behavior_vm = SymEvoVM()
    behavior_probes = _make_behavior_probes(
        config.proxy_dim,
        seed + island_id * 7919 + 12345,
        config.qd_probe_count,
    )
    behavior_archive = {}

    dead_code_stats = DeadCodeStats()
    rejected_for_dead_code = 0
    simplified_count = 0
    duplicate_candidates = 0

    # --- Evolution track state ---
    best_logged_loss = float('inf')
    best_proxy_individual = None

    # --- Initialize local population ---
    population = []  # list of {genome, fitness, per_function}
    best_fitness = float('inf')

    attempts = 0

    while len(population) < config.local_pop_size and attempts < config.local_pop_size * 20:
        genome = generator.generate_random_genome()
        if not should_evaluate(genome, config.max_dead_ratio):
            rejected_for_dead_code += 1
            attempts += 1
            continue
        genome = simplify_genome(genome)
        simplified_count += 1
        phenotype_hash = phenotype_fingerprint(genome)
        if any(item.get('phenotype_hash') == phenotype_hash for item in population):
            duplicate_candidates += 1
            attempts += 1
            continue
        eval_seed = _proxy_eval_seed(config)
        result = proxy_eval.evaluate(genome, seed=eval_seed)
        if result['valid']:
            desc = _behavior_descriptor(genome, behavior_vm, behavior_probes, seed + attempts)
            _archive_update(
                behavior_archive, genome, result['fitness'],
                result.get('per_function', {}), desc, config
            )
            dead_code_stats.record(genome)
            individual = _make_individual(
                genome,
                result['fitness'],
                result.get('per_function', {}),
                eval_seed=eval_seed,
                per_function_error=result.get('per_function_error', {}),
                proxy_result=result,
            )
            population.append(individual)
            if result['fitness'] < best_fitness:
                best_fitness = result['fitness']
                best_proxy_individual = _make_individual(
                    copy.deepcopy(genome),
                    result['fitness'],
                    result.get('per_function', {}),
                    eval_seed=eval_seed,
                    per_function_error=result.get('per_function_error', {}),
                    proxy_result=result,
                )
        attempts += 1

    population.sort(key=lambda x: x['fitness'])
    if not population:
        result_queue.put({
            'type': 'log',
            'island_id': island_id,
            'message': (
                "Initialization produced no proxy-valid genomes | "
                f"dead_code_rejected={rejected_for_dead_code}"
            ),
        })
        result_queue.put({
            'type': 'final',
            'island_id': island_id,
            'algorithms': [],
            'best_proxy': None,
            'dead_code_stats': {
                'rejected': rejected_for_dead_code,
                'simplified': simplified_count,
                'avg_dead_ratio': dead_code_stats.avg_dead_ratio,
            },
        })
        return

    # Log initialization
    if population and func_names:
        valid_pop = [p for p in population if _is_valid(p, func_names)]
        if valid_pop:
            best_init = min(valid_pop, key=lambda x: x['fitness'])
            if track_path is not None:
                best_logged_loss = float(best_init['fitness'])
                _append_track_event(track_path, {
                    'cycle': 0,
                    'island_id': island_id,
                    'loss': best_logged_loss,
                    'candidate_fitness': float(best_init['fitness']),
                    'algorithm': SymEvoGenerator().to_str(best_init['genome']),
                    'genome': _genome_to_dict(best_init['genome']),
                    'genome_hash': best_init['genome_hash'],
                    'phenotype_hash': best_init['phenotype_hash'],
                    'per_function': copy.deepcopy(best_init.get('per_function', {})),
                    'per_function_error': copy.deepcopy(best_init.get('per_function_error', {})),
                    'per_function_log_error': copy.deepcopy(best_init.get('per_function_log_error', {})),
                    'raw_error_fitness': best_init.get('raw_error_fitness'),
                    'fitness_metric': best_init.get('fitness_metric'),
                    'eval_seed': best_init.get('eval_seed'),
                    'mutation': 'initial_population',
                })
            result_queue.put({'type': 'log', 'island_id': island_id,
                              'message': (
                                  f"Init done | Best proxy-score={best_init['fitness']:.6e}"
                                  f"{_format_error_values(best_init.get('per_function_error', {}))}"
                                  f"{_format_log_errors(best_init.get('per_function_log_error', {}))}"
                              )})

    # --- Evolution loop ---
    log_interval = 10
    cycles_since_improvement = 0

    for cycle in range(config.cycles_per_island):
        cycle_improved = False
        for individual in population:
            assert_fresh_individual(individual)

        # Migration import
        if shared_elite_pool is not None and cycle % config.migration_interval == 0:
            try:
                while not shared_elite_pool.empty():
                    imported = shared_elite_pool.get_nowait()
                    imported_genome = clone_genome(imported['genome'])
                    imported_hash = genome_fingerprint(imported_genome)
                    if imported.get('genome_hash') not in (None, imported_hash):
                        continue
                    imported_phenotype_hash = phenotype_fingerprint(imported_genome)
                    if any(
                        item.get('phenotype_hash') == imported_phenotype_hash
                        for item in population
                    ):
                        duplicate_candidates += 1
                        continue
                    migration_seed = _proxy_eval_seed(config)
                    migration_result = proxy_eval.evaluate(
                        imported_genome, seed=migration_seed
                    )
                    if not migration_result['valid']:
                        continue
                    imported_fitness = migration_result['fitness']
                    imported_entry = _make_individual(
                        imported_genome,
                        imported_fitness,
                        migration_result.get('per_function', {}),
                        from_island=imported.get('from_island'),
                        eval_seed=migration_seed,
                        per_function_error=migration_result.get(
                            'per_function_error', {}
                        ),
                        proxy_result=migration_result,
                    )
                    if _should_replace_worst(population, imported_fitness):
                        population[-1] = imported_entry
                        population.sort(key=lambda x: x['fitness'])
                        current_best = population[0]
                        if current_best['fitness'] < best_fitness:
                            best_fitness = current_best['fitness']
                            best_proxy_individual = _snapshot_individual(current_best)
                            cycles_since_improvement = 0
                            cycle_improved = True
                            if (
                                track_path is not None
                                and current_best['fitness'] < best_logged_loss
                            ):
                                best_logged_loss = current_best['fitness']
                                _append_track_event(track_path, {
                                    'cycle': cycle + 1,
                                    'island_id': island_id,
                                    'loss': float(current_best['fitness']),
                                    'candidate_fitness': float(current_best['fitness']),
                                    'algorithm': SymEvoGenerator().to_str(
                                        current_best['genome']
                                    ),
                                    'genome': _genome_to_dict(current_best['genome']),
                                    'genome_hash': current_best['genome_hash'],
                                    'phenotype_hash': current_best['phenotype_hash'],
                                    'per_function': copy.deepcopy(
                                        current_best.get('per_function', {})
                                    ),
                                    'per_function_error': copy.deepcopy(
                                        current_best.get('per_function_error', {})
                                    ),
                                    'per_function_log_error': copy.deepcopy(
                                        current_best.get('per_function_log_error', {})
                                    ),
                                    'raw_error_fitness': current_best.get(
                                        'raw_error_fitness'
                                    ),
                                    'fitness_metric': current_best.get('fitness_metric'),
                                    'eval_seed': current_best.get('eval_seed'),
                                    'mutation': 'migration',
                                    'source_island': current_best.get('from_island'),
                                })
            except Exception:
                pass

        # Rejected or duplicate variation skips only this one-shot attempt.
        # Cycle-end maintenance, including promotion, must always run.
        for _variation_attempt in range(1):
            # Parent selection and variation
            idx1 = random.randint(0, min(5, len(population) - 1))
            idx2 = random.randint(0, len(population) - 1)
            parent1_entry = population[idx1]
            promotion_parent = False
            if promotion_archive and random.random() < config.promotion_parent_prob:
                parent1_entry = random.choice(
                    promotion_archive[:min(4, len(promotion_archive))]
                )
                assert_fresh_individual(parent1_entry)
                promotion_parent = True
            parent1 = parent1_entry['genome']
            parent2 = population[idx2]['genome']

            use_crossover = random.random() < 0.7
            variation_label = 'crossover+mutate' if use_crossover else 'mutate'
            if promotion_parent:
                variation_label = f'long_horizon_parent+{variation_label}'
            child = generator.crossover(parent1, parent2) if use_crossover else generator.mutate(parent1)
            child = generator.mutate(child)

            if not should_evaluate(child, config.max_dead_ratio):
                rejected_for_dead_code += 1
                continue
            child = simplify_genome(child)
            simplified_count += 1

            child_phenotype_hash = phenotype_fingerprint(child)
            if any(
                item.get('phenotype_hash') == child_phenotype_hash
                for item in population
            ):
                duplicate_candidates += 1
                continue

            eval_seed = _proxy_eval_seed(config)
            result = proxy_eval.evaluate(child, seed=eval_seed)
            will_replace = result['valid'] and _should_replace_worst(
                population, result['fitness']
            )
            if result['valid']:
                child_desc = _behavior_descriptor(child, behavior_vm, behavior_probes, seed + cycle)
                _archive_update(
                    behavior_archive, child, result['fitness'],
                    result.get('per_function', {}), child_desc, config
                )
            if will_replace:
                dead_code_stats.record(child)
                child_entry = _make_individual(
                    child,
                    result['fitness'],
                    result.get('per_function', {}),
                    eval_seed=eval_seed,
                    per_function_error=result.get('per_function_error', {}),
                    proxy_result=result,
                )
                population[-1] = child_entry
                population.sort(key=lambda x: x['fitness'])

                if result['fitness'] < best_fitness:
                    best_fitness = result['fitness']
                    best_proxy_individual = _snapshot_individual(child_entry)
                    cycles_since_improvement = 0
                    cycle_improved = True

                    # Log equal-weighted proxy-loss improvements.
                    if track_path is not None and func_names and result.get('per_function'):
                        valid_pop_now = [p for p in population if _is_valid(p, func_names)]
                        if valid_pop_now:
                            best_now = min(valid_pop_now, key=lambda x: x['fitness'])
                            cur_loss = best_now['fitness']
                            if cur_loss < best_logged_loss:
                                best_logged_loss = cur_loss
                                algo_str = SymEvoGenerator().to_str(child)
                                _append_track_event(track_path, {
                                    'cycle': cycle + 1,
                                    'island_id': island_id,
                                    'loss': cur_loss,
                                    'candidate_fitness': float(result['fitness']),
                                    'algorithm': algo_str,
                                    'genome': _genome_to_dict(child),
                                    'genome_hash': child_entry['genome_hash'],
                                    'phenotype_hash': child_entry['phenotype_hash'],
                                    'per_function': copy.deepcopy(result.get('per_function', {})),
                                    'per_function_error': copy.deepcopy(result.get('per_function_error', {})),
                                    'per_function_log_error': copy.deepcopy(result.get('per_function_log_error', {})),
                                    'raw_error_fitness': result.get('raw_error_fitness'),
                                    'fitness_metric': result.get('fitness_metric'),
                                    'eval_seed': eval_seed,
                                    'mutation': variation_label,
                                })

                    # Migration export
                    if shared_elite_pool is not None:
                        pf = result.get('per_function', {})
                        if pf and all(np.isfinite(float(v)) for v in pf.values()):
                            try:
                                shared_elite_pool.put_nowait({
                                    'genome': clone_genome(child),
                                    'genome_hash': genome_fingerprint(child),
                                    'phenotype_hash': phenotype_fingerprint(child),
                                    'fitness': result['fitness'],
                                    'per_function': copy.deepcopy(pf),
                                    'per_function_error': copy.deepcopy(result.get('per_function_error', {})),
                                    'per_function_log_error': copy.deepcopy(result.get('per_function_log_error', {})),
                                    'raw_error_fitness': result.get('raw_error_fitness'),
                                    'fitness_metric': result.get('fitness_metric'),
                                    'eval_seed': eval_seed,
                                    'from_island': island_id,
                                })
                            except Exception:
                                pass

        if not cycle_improved:
            cycles_since_improvement += 1

        if (
            config.stagnation_patience
            and cycles_since_improvement >= config.stagnation_patience
            and population
        ):
            restart_count = max(1, int(len(population) * config.stagnation_restart_fraction))
            restart_count = min(restart_count, len(population))
            new_individuals = []
            attempts_restart = 0
            max_attempts_restart = restart_count * 20
            elite_genome = population[0]['genome'] if population else None
            current_desc = _behavior_descriptor(
                elite_genome, behavior_vm, behavior_probes, seed + cycle + 500000
            ) if elite_genome is not None else None
            while len(new_individuals) < restart_count and attempts_restart < max_attempts_restart:
                genome = _make_qd_child(
                    generator, behavior_archive, elite_genome, current_desc, config
                )
                if not should_evaluate(genome, config.max_dead_ratio):
                    rejected_for_dead_code += 1
                    attempts_restart += 1
                    continue
                genome = simplify_genome(genome)
                simplified_count += 1
                eval_seed = _proxy_eval_seed(config)
                result = proxy_eval.evaluate(genome, seed=eval_seed)
                if result['valid']:
                    desc = _behavior_descriptor(
                        genome, behavior_vm, behavior_probes,
                        seed + cycle + attempts_restart + 2000000
                    )
                    if (
                        current_desc is not None
                        and desc is not None
                        and np.linalg.norm(desc - current_desc) < config.qd_novelty_threshold
                    ):
                        attempts_restart += 1
                        continue
                    _archive_update(
                        behavior_archive, genome, result['fitness'],
                        result.get('per_function', {}), desc, config
                    )
                    dead_code_stats.record(genome)
                    new_individuals.append(_make_individual(
                        genome,
                        result['fitness'],
                        result.get('per_function', {}),
                        eval_seed=eval_seed,
                        per_function_error=result.get('per_function_error', {}),
                        proxy_result=result,
                    ))
                attempts_restart += 1

            if new_individuals:
                population.sort(key=lambda x: x['fitness'])
                keep_count = len(population) - len(new_individuals)
                population = population[:keep_count] + new_individuals
                population.sort(key=lambda x: x['fitness'])
                if population[0]['fitness'] < best_fitness:
                    best_fitness = population[0]['fitness']
                    best_proxy_individual = _snapshot_individual(population[0])
                    if track_path is not None:
                        _append_track_event(track_path, {
                            'cycle': cycle + 1,
                            'island_id': island_id,
                            'loss': best_fitness,
                            'candidate_fitness': float(population[0]['fitness']),
                            'algorithm': SymEvoGenerator().to_str(population[0]['genome']),
                            'genome': _genome_to_dict(population[0]['genome']),
                            'genome_hash': population[0]['genome_hash'],
                            'phenotype_hash': population[0]['phenotype_hash'],
                            'per_function': copy.deepcopy(population[0].get('per_function', {})),
                            'per_function_error': copy.deepcopy(population[0].get('per_function_error', {})),
                            'per_function_log_error': copy.deepcopy(population[0].get('per_function_log_error', {})),
                            'raw_error_fitness': population[0].get('raw_error_fitness'),
                            'fitness_metric': population[0].get('fitness_metric'),
                            'eval_seed': population[0].get('eval_seed'),
                            'mutation': 'qd_injection',
                        })
                result_queue.put({
                    'type': 'log',
                    'island_id': island_id,
                    'message': (
                        f"Cycle {cycle+1:4d} | QD "
                        f"stagnation injection added {len(new_individuals)} candidates "
                        f"(archive={len(behavior_archive)})"
                    ),
                })
                if track_path is not None:
                    _append_track_event(track_path, {
                        'cycle': cycle + 1,
                        'event': 'qd_stagnation_injection',
                        'injected': len(new_individuals),
                        'archive_size': len(behavior_archive),
                        'best_loss': best_fitness,
                        'best_per_function_error': copy.deepcopy(population[0].get('per_function_error', {})),
                        'best_per_function_log_error': copy.deepcopy(population[0].get('per_function_log_error', {})),
                    })
            cycles_since_improvement = 0

        if (
            config.promotion_interval > 0
            and (cycle + 1) % config.promotion_interval == 0
        ):
            promotion_batch = []
            for individual in sorted(population, key=lambda item: item['fitness']):
                assert_fresh_individual(individual)
                if individual['phenotype_hash'] in promoted_hashes:
                    continue
                promotion_batch.append(individual)
                if len(promotion_batch) >= config.promotion_top_k:
                    break

            promoted_now = []
            for individual in promotion_batch:
                promotion_attempts += 1
                promoted_hashes.add(individual['phenotype_hash'])
                long_result = promotion_eval.evaluate(
                    individual['genome'], seed=config.promotion_seed
                )
                if not long_result['valid']:
                    continue
                promotion_valid += 1
                promoted = _make_individual(
                    individual['genome'],
                    individual['fitness'],
                    individual.get('per_function', {}),
                    eval_seed=individual.get('eval_seed'),
                    per_function_error=individual.get('per_function_error', {}),
                    per_function_log_error=individual.get('per_function_log_error', {}),
                    raw_error_fitness=individual.get('raw_error_fitness'),
                    fitness_metric=individual.get('fitness_metric'),
                )
                promoted.update({
                    'promotion_fitness': float(long_result['fitness']),
                    'promotion_fitness_metric': long_result.get('fitness_metric'),
                    'promotion_raw_error_fitness': long_result.get('raw_error_fitness'),
                    'promotion_per_function': copy.deepcopy(long_result.get('per_function', {})),
                    'promotion_per_function_error': copy.deepcopy(
                        long_result.get('per_function_error', {})
                    ),
                    'promotion_per_function_log_error': copy.deepcopy(
                        long_result.get('per_function_log_error', {})
                    ),
                    'promotion_eval_seed': int(config.promotion_seed),
                    'promotion_cycle': cycle + 1,
                    'promotion_max_gen': int(config.promotion_max_gen),
                    'promotion_n_seeds': int(config.promotion_n_seeds),
                })
                promoted_now.append(promoted)
                promotion_archive.append(promoted)

            promotion_archive = _deduplicate_candidates(
                promotion_archive, score_key='promotion_fitness'
            )
            promotion_archive.sort(key=lambda item: item['promotion_fitness'])
            promotion_archive = promotion_archive[:config.promotion_archive_max]
            best_long = (
                promotion_archive[0]['promotion_fitness']
                if promotion_archive else float('inf')
            )
            archive_hashes = {item['phenotype_hash'] for item in promotion_archive}
            result_queue.put({
                'type': 'log',
                'island_id': island_id,
                'message': (
                    f"Cycle {cycle+1:4d} | Long-horizon promotion "
                    f"evaluated={len(promotion_batch)} valid={len(promoted_now)} "
                    f"archive={len(promotion_archive)} best={best_long:.6e}"
                ),
            })
            if track_path is not None:
                _append_track_event(track_path, {
                    'cycle': cycle + 1,
                    'event': 'long_horizon_promotion',
                    'island_id': island_id,
                    'evaluated': len(promotion_batch),
                    'valid': len(promoted_now),
                    'archive_size': len(promotion_archive),
                    'best_promotion_fitness': best_long,
                    'candidates': [
                        {
                            'genome_hash': item['genome_hash'],
                            'phenotype_hash': item['phenotype_hash'],
                            'proxy_fitness': item['fitness'],
                            'promotion_fitness': item['promotion_fitness'],
                            'promotion_archive_survived': item['phenotype_hash'] in archive_hashes,
                            'promotion_per_function_error': copy.deepcopy(
                                item.get('promotion_per_function_error', {})
                            ),
                        }
                        for item in promoted_now
                    ],
                })

        # Periodic logging
        if (cycle + 1) % log_interval == 0 and func_names:
            valid_pop = [p for p in population if _is_valid(p, func_names)]
            if valid_pop:
                best_alg = min(valid_pop, key=lambda x: x['fitness'])
                result_queue.put({'type': 'log', 'island_id': island_id,
                                  'message': (
                                      f"Cycle {cycle+1:4d} | Best proxy-score={best_alg['fitness']:.6e}"
                                      f"{_format_error_values(best_alg.get('per_function_error', {}))}"
                                      f"{_format_log_errors(best_alg.get('per_function_log_error', {}))}"
                                  )})

    population.sort(key=lambda item: item['fitness'])
    if population and (
        best_proxy_individual is None
        or population[0]['fitness'] < best_proxy_individual['fitness']
    ):
        best_proxy_individual = _snapshot_individual(population[0])
        best_fitness = population[0]['fitness']

    # Send compact final results through the manager queue.
    result_queue.put({
        'type': 'final', 'island_id': island_id,
        'algorithms': [
            {
                'genome': clone_genome(p['genome']),
                'genome_hash': p['genome_hash'],
                'phenotype_hash': p['phenotype_hash'],
                'proxy_fitness': p['fitness'],
                'proxy_per_function': copy.deepcopy(p.get('per_function', {})),
                'proxy_per_function_error': copy.deepcopy(p.get('per_function_error', {})),
                'proxy_per_function_log_error': copy.deepcopy(p.get('per_function_log_error', {})),
                'proxy_raw_error_fitness': p.get('raw_error_fitness'),
                'proxy_fitness_metric': p.get('fitness_metric'),
                'proxy_eval_seed': p.get('eval_seed'),
            }
            for p in population[:config.n_algorithms_to_keep]
        ],
        'best_proxy': {
            'genome': clone_genome(best_proxy_individual['genome']),
            'genome_hash': best_proxy_individual['genome_hash'],
            'phenotype_hash': best_proxy_individual['phenotype_hash'],
            'proxy_fitness': best_proxy_individual['fitness'],
            'proxy_per_function': copy.deepcopy(best_proxy_individual.get('per_function', {})),
            'proxy_per_function_error': copy.deepcopy(best_proxy_individual.get('per_function_error', {})),
            'proxy_per_function_log_error': copy.deepcopy(best_proxy_individual.get('per_function_log_error', {})),
            'proxy_raw_error_fitness': best_proxy_individual.get('raw_error_fitness'),
            'proxy_fitness_metric': best_proxy_individual.get('fitness_metric'),
            'proxy_eval_seed': best_proxy_individual.get('eval_seed'),
        } if best_proxy_individual is not None else None,
        'dead_code_stats': {'rejected': rejected_for_dead_code, 'simplified': simplified_count,
                            'duplicates_rejected': duplicate_candidates,
                            'promotion_attempts': promotion_attempts,
                            'promotion_valid': promotion_valid,
                            'avg_dead_ratio': dead_code_stats.avg_dead_ratio},
    })




def _is_valid(p, func_names):
    pf = p.get('per_function', {})
    return pf and all(np.isfinite(float(pf.get(f, float('inf')))) for f in func_names)




# ============================================================
# Discovery pipeline
# ============================================================

def run_discovery(config: SymEvoConfig, seed: int = 32):
    """Run SymEvo and select the unique phenotype with minimum proxy loss."""
    print("=" * 80)
    print("SymEvo DISCOVERY RUN")
    print("=" * 80)
    print(f"Start: {datetime.now():%Y-%m-%d %H:%M:%S}")
    print(
        f"  Islands={config.n_islands}  cycles={config.cycles_per_island}  "
        f"initial_programs={config.local_pop_size}"
    )
    print(
        f"  Direct proxy: F{list(config.proxy_funcs)}  D={config.proxy_dim}  "
        f"population={config.proxy_pop_size}  generations={config.proxy_max_gen}  "
        f"common_seeds={config.proxy_n_seeds}"
    )
    print("  Replacement: improve local worst")
    print("  Selection: minimum proxy loss; no held-out evaluation")
    print()

    manager = Manager()
    result_queue = manager.Queue()
    shared_elite_pool = manager.Queue(maxsize=100)

    os.makedirs(config.output_dir, exist_ok=True)
    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    track_path = os.path.join(
        config.output_dir, f"evolution_track_{run_timestamp}.jsonl"
    )
    _append_track_event(
        track_path,
        {
            "type": "run_start",
            "timestamp": datetime.now().isoformat(),
            "method": "SymEvo",
            "benchmark": "CEC2017Real",
            "seed": int(seed),
            "selection_rule": "minimum_proxy_loss_only",
            "heldout_evaluation": False,
            "config": asdict(config),
        },
    )
    print(f"Evolution track: {track_path}")

    processes = [
        Process(
            target=island_worker,
            args=(
                island_id,
                config,
                result_queue,
                seed + island_id * 10000,
                shared_elite_pool,
                track_path,
            ),
        )
        for island_id in range(config.n_islands)
    ]
    for process in processes:
        process.start()
    print(f"Started {len(processes)} workers")

    candidates = []
    proxy_incumbents = []
    finished = 0
    started_at = time.time()
    dead_code_rejected = 0
    duplicate_candidates = 0
    promotion_attempts = 0
    promotion_valid = 0

    while finished < config.n_islands:
        try:
            result = result_queue.get(timeout=1)
            if result["type"] == "log":
                print(f"  Island {result['island_id']:2d} | {result['message']}")
            elif result["type"] == "final":
                finished += 1
                candidates.extend(result["algorithms"])
                if result.get("best_proxy") is not None:
                    proxy_incumbents.append(result["best_proxy"])
                stats = result.get("dead_code_stats", {})
                dead_code_rejected += stats.get("rejected", 0)
                duplicate_candidates += stats.get("duplicates_rejected", 0)
                promotion_attempts += stats.get("promotion_attempts", 0)
                promotion_valid += stats.get("promotion_valid", 0)
                print(
                    f"  Island {result['island_id']} done "
                    f"({finished}/{config.n_islands})"
                )
        except Empty:
            if not any(process.is_alive() for process in processes):
                break

    for process in processes:
        process.join(timeout=10)

    elapsed_seconds = time.time() - started_at
    candidates.extend(proxy_incumbents)
    candidates = _deduplicate_candidates(candidates, score_key="proxy_fitness")
    candidates.sort(key=lambda item: item.get("proxy_fitness", float("inf")))
    if not candidates:
        raise RuntimeError("Discovery produced no valid optimizer programs")

    selected = candidates[0]
    if genome_fingerprint(selected["genome"]) != selected["genome_hash"]:
        raise RuntimeError("Selected genome changed before export")

    generator = SymEvoGenerator()
    print(f"\nDiscovery completed in {elapsed_seconds / 60:.1f} min")
    print(f"Unique proxy-ranked phenotypes: {len(candidates)}")
    print(f"Dead-code rejections: {dead_code_rejected}")
    print(f"Canonical duplicates rejected: {duplicate_candidates}")
    print(
        "Long-horizon promotion: "
        f"attempts={promotion_attempts}, valid={promotion_valid}"
    )
    print("\nSelected minimum-proxy-loss genome:")
    print(generator.to_str(selected["genome"]))
    print(f"Proxy loss: {selected['proxy_fitness']:.12g}")

    _save_results(
        config=config,
        selected=selected,
        elapsed_seconds=elapsed_seconds,
        candidate_count=len(candidates),
        generator=generator,
        seed=seed,
    )
    return selected["genome"]


def _save_results(config: SymEvoConfig, selected: Dict, elapsed_seconds: float,
                  candidate_count: int, generator, seed: int) -> None:
    """Save only the proxy-selected optimizer, genome, and discovery summary."""
    from .code_generator import CodeGenerator

    os.makedirs(config.output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    optimizer_path = os.path.join(
        config.output_dir, f"GStar_{timestamp}.py"
    )
    genome_path = os.path.join(
        config.output_dir, f"genome_{timestamp}.json"
    )
    summary_path = os.path.join(
        config.output_dir, f"discovery_summary_{timestamp}.json"
    )

    CodeGenerator().save(selected["genome"], optimizer_path, "GStar")
    metadata = {
        "timestamp": timestamp,
        "kind": "proxy_best",
        "selection_rule": "minimum_proxy_loss_only",
        "heldout_data_used_for_selection": False,
        "seed": int(seed),
        "genome_hash": selected["genome_hash"],
        "phenotype_hash": selected["phenotype_hash"],
        "proxy_fitness": selected["proxy_fitness"],
        "proxy_fitness_metric": selected.get("proxy_fitness_metric"),
        "proxy_per_function_error": selected.get(
            "proxy_per_function_error", {}
        ),
        "proxy_per_function_log_error": selected.get(
            "proxy_per_function_log_error", {}
        ),
        "proxy_eval_seed": selected.get("proxy_eval_seed"),
        "config": asdict(config),
        "algorithm": generator.to_str(selected["genome"]),
    }
    _save_genome_json(genome_path, selected["genome"], metadata)

    summary = {
        "schema_version": 1,
        "method": "SymEvo",
        "selection_rule": "minimum_proxy_loss_only",
        "heldout_evaluation": False,
        "seed": int(seed),
        "elapsed_seconds": float(elapsed_seconds),
        "unique_candidate_count": int(candidate_count),
        "config": asdict(config),
        "selected": {
            "genome_hash": selected["genome_hash"],
            "phenotype_hash": selected["phenotype_hash"],
            "proxy_fitness": selected["proxy_fitness"],
            "proxy_fitness_metric": selected.get("proxy_fitness_metric"),
            "proxy_per_function_error": selected.get(
                "proxy_per_function_error", {}
            ),
            "proxy_per_function_log_error": selected.get(
                "proxy_per_function_log_error", {}
            ),
        },
        "files": {
            "optimizer": optimizer_path,
            "genome": genome_path,
        },
    }
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, default=_json_default)

    print(f"Saved optimizer: {optimizer_path}")
    print(f"Saved genome: {genome_path}")
    print(f"Saved summary: {summary_path}")
