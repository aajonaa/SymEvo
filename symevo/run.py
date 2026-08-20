"""Command-line entry point for SymEvo optimizer discovery."""

from __future__ import annotations

import argparse

from symevo.config import gstar_config, quick_config, validate_config
from symevo.island_model import run_discovery


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Discover a symbolic optimizer with the manuscript SymEvo method."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--quick",
        action="store_true",
        help="Run a reduced-cost functionality check of the same method.",
    )
    mode.add_argument(
        "--reproduce-gstar",
        action="store_true",
        help="Use the exact configuration that produced the reported g-star.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=32,
        help="Discovery seed (the reported g-star used 32).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Override the output directory without changing the discovery method.",
    )
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    if args.reproduce_gstar and args.seed != 32:
        parser.error("--reproduce-gstar requires the reported discovery seed, 32")

    config = (
        gstar_config(args.output_dir)
        if args.reproduce_gstar
        else quick_config(args.output_dir)
    )
    validate_config(config)
    label = "G-STAR REPRODUCTION" if args.reproduce_gstar else "QUICK CHECK"

    print(f"\n{label}")
    print(f"  Islands: {config.n_islands}")
    print(f"  Initial programs per island: {config.local_pop_size}")
    print(f"  Cycles per island: {config.cycles_per_island}")
    print(f"  Proxy functions: {list(config.proxy_funcs)}")
    print(
        f"  Direct proxy evaluation: D={config.proxy_dim}, "
        f"population={config.proxy_pop_size}, generations={config.proxy_max_gen}, "
        f"common seeds={config.proxy_n_seeds}"
    )
    print("  Replacement: improve the local worst program")
    print("  Recovery: QD reinjection after stagnation")
    print("  Migration: receiver-side proxy reevaluation")
    print(
        f"  Long-horizon promotion: every {config.promotion_interval} cycles, "
        f"top {config.promotion_top_k}, generations={config.promotion_max_gen}"
    )
    print("  Final selection: minimum proxy loss only")
    print(f"  Output: {config.output_dir}\n")

    run_discovery(config, seed=args.seed)


if __name__ == "__main__":
    main()
