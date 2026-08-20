"""Genome representation for rank-conditioned SymEvo programs."""

import json
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any, Dict, List, Tuple


class OpCodes(IntEnum):
    """Inputs and operations available to evolved candidate programs."""

    DIR_TO_BEST = 0
    DIR_TO_BETTER = 1
    DIR_TO_WORSE = 2
    DIR_TO_MEAN = 3
    DIR_RAND_DIFF = 4
    DIR_HIST = 5
    X_SELF = 6

    ADD = 100
    NEG = 200
    MUL_CONST = 300
    MUL_RAND = 301
    MUL_SF = 302
    MUL_MASK = 303
    MUL_ADAPTIVE = 304
    MUL_MASK_ADAPTIVE = 305


INPUT_REGISTERS = list(range(7))
SCRATCH_REGISTERS = list(range(20, 30))
NUM_REGISTERS = 30

SCHEDULE_TYPES = {
    "constant": {
        "params": ["value"],
        "doc": "Constant value throughout optimization",
    },
    "linear_decay": {
        "params": ["initial", "final"],
        "doc": "Linear interpolation from an initial to a final value",
    },
    "linear_growth": {
        "params": ["initial", "final"],
        "doc": "Linear interpolation from an initial to a final value",
    },
    "exp_decay": {
        "params": ["initial", "final", "rate"],
        "doc": "Exponential decay toward a final value",
    },
    "brownian": {
        "params": ["base", "variance"],
        "doc": "Gaussian perturbation around a base value",
    },
    "sqrt_decay": {
        "params": ["initial", "final"],
        "doc": "Square-root decay from an initial to a final value",
    },
}

OPERATIONS = [
    (OpCodes.ADD, "binary"),
    (OpCodes.MUL_CONST, "scaling"),
    (OpCodes.MUL_RAND, "scaling"),
    (OpCodes.MUL_SF, "scaling"),
    (OpCodes.MUL_MASK, "scaling"),
    (OpCodes.MUL_ADAPTIVE, "scaling"),
    (OpCodes.MUL_MASK_ADAPTIVE, "scaling"),
    (OpCodes.NEG, "unary"),
]
OP_CODES = [operation for operation, _ in OPERATIONS]
OP_TYPES = {operation: kind for operation, kind in OPERATIONS}

INPUT_NAMES = {
    0: "d_best",
    1: "d_better",
    2: "d_worse",
    3: "d_mean",
    4: "d_diff",
    5: "d_hist",
    6: "x",
}
OP_NAMES = {
    100: "+",
    200: "neg",
    300: "*c",
    301: "*U",
    302: "*SF",
    303: "*mask",
    304: "*adaptive",
    305: "*mask_adaptive",
}


@dataclass
class SymEvoGenome:
    """Three rank-conditioned rules with shared evolved schedules."""

    elite_rule: List[Tuple]
    middle_rule: List[Tuple]
    bottom_rule: List[Tuple]
    schedules: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    elite_threshold: float = 0.2
    middle_threshold: float = 0.7


def load_genome(path: str | Path) -> SymEvoGenome:
    """Load a serialized rank-conditioned SymEvo genome."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    raw = payload.get("genome", payload)
    required = {"elite_rule", "middle_rule", "bottom_rule"}
    missing = sorted(required - set(raw))
    if missing:
        raise ValueError(f"Serialized SymEvo genome is missing: {', '.join(missing)}")
    return SymEvoGenome(
        elite_rule=[tuple(instruction) for instruction in raw["elite_rule"]],
        middle_rule=[tuple(instruction) for instruction in raw["middle_rule"]],
        bottom_rule=[tuple(instruction) for instruction in raw["bottom_rule"]],
        schedules=raw.get("schedules", {}),
        elite_threshold=float(raw.get("elite_threshold", 0.2)),
        middle_threshold=float(raw.get("middle_threshold", 0.7)),
    )
