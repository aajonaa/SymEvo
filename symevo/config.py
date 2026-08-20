"""The manuscript-faithful SymEvo discovery configuration."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Tuple


PROXY_FUNCTIONS: Tuple[int, ...] = (1, 4, 9, 12, 18, 23)


@dataclass(frozen=True)
class SymEvoConfig:
    """Configuration of the discovery process reported in the manuscript."""

    # Distributed evolution
    n_islands: int = 64
    cycles_per_island: int = 1000
    local_pop_size: int = 30
    migration_interval: int = 10

    # QD stagnation recovery
    stagnation_patience: int = 300
    stagnation_restart_fraction: float = 0.5
    qd_probe_count: int = 8
    qd_archive_max: int = 200
    qd_mutation_steps: int = 3
    qd_novelty_threshold: float = 0.15

    # Direct proxy evaluation on the discovery functions
    proxy_funcs: Tuple[int, ...] = PROXY_FUNCTIONS
    proxy_dim: int = 30
    proxy_pop_size: int = 30
    proxy_max_gen: int = 1000
    proxy_n_seeds: int = 3
    proxy_balance_weight: float = 0.5
    proxy_common_seed: int = 32

    # Program screening
    max_dead_ratio: float = 0.7

    # Long-horizon promotion on the same proxy functions
    promotion_interval: int = 100
    promotion_top_k: int = 2
    promotion_max_gen: int = 10000
    promotion_n_seeds: int = 1
    promotion_seed: int = 20260531
    promotion_archive_max: int = 8
    promotion_parent_prob: float = 0.25

    # Output
    output_dir: str = "outputs/gstar_reproduction"
    n_algorithms_to_keep: int = 10


def gstar_config(output_dir: str | None = None) -> SymEvoConfig:
    """Return the exact configuration used for the reported discovery run."""
    config = SymEvoConfig()
    return replace(config, output_dir=output_dir) if output_dir else config


def quick_config(output_dir: str | None = None) -> SymEvoConfig:
    """Return a reduced-cost smoke configuration of the same discovery method."""
    config = replace(
        SymEvoConfig(),
        n_islands=1,
        cycles_per_island=2,
        local_pop_size=10,
        proxy_max_gen=100,
        proxy_n_seeds=1,
        output_dir="outputs/quick",
    )
    return replace(config, output_dir=output_dir) if output_dir else config


def validate_config(config: SymEvoConfig) -> None:
    """Reject invalid computational budgets before starting worker processes."""
    positive = {
        "n_islands": config.n_islands,
        "cycles_per_island": config.cycles_per_island,
        "local_pop_size": config.local_pop_size,
        "migration_interval": config.migration_interval,
        "stagnation_patience": config.stagnation_patience,
        "qd_probe_count": config.qd_probe_count,
        "qd_archive_max": config.qd_archive_max,
        "qd_mutation_steps": config.qd_mutation_steps,
        "proxy_dim": config.proxy_dim,
        "proxy_pop_size": config.proxy_pop_size,
        "proxy_max_gen": config.proxy_max_gen,
        "proxy_n_seeds": config.proxy_n_seeds,
        "promotion_interval": config.promotion_interval,
        "promotion_top_k": config.promotion_top_k,
        "promotion_max_gen": config.promotion_max_gen,
        "promotion_n_seeds": config.promotion_n_seeds,
        "promotion_archive_max": config.promotion_archive_max,
        "n_algorithms_to_keep": config.n_algorithms_to_keep,
    }
    invalid = [name for name, value in positive.items() if int(value) <= 0]
    if invalid:
        raise ValueError(f"Configuration values must be positive: {', '.join(invalid)}")
    if tuple(config.proxy_funcs) != PROXY_FUNCTIONS:
        raise ValueError(f"The manuscript discovery set is fixed to {PROXY_FUNCTIONS}")
    if config.proxy_dim != 30:
        raise ValueError("The manuscript discovery dimension is fixed to 30")
    if config.promotion_max_gen <= config.proxy_max_gen:
        raise ValueError("Long-horizon promotion must exceed the proxy horizon")
    if not 0.0 < config.stagnation_restart_fraction <= 1.0:
        raise ValueError("stagnation_restart_fraction must be in (0, 1]")
    if not 0.0 <= config.max_dead_ratio <= 1.0:
        raise ValueError("max_dead_ratio must be in [0, 1]")
    if config.qd_novelty_threshold < 0.0:
        raise ValueError("qd_novelty_threshold must be nonnegative")
    if config.proxy_balance_weight < 0.0:
        raise ValueError("proxy_balance_weight must be nonnegative")
    if not 0.0 <= config.promotion_parent_prob <= 1.0:
        raise ValueError("promotion_parent_prob must be in [0, 1]")
