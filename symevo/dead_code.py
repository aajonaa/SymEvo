"""Backward liveness analysis — detect and remove dead instructions."""

import copy

from typing import List, Tuple, Set


def _sources(instr: Tuple) -> Set[int]:
    """Registers read by an instruction (ADD uses src1+src2; others only src1)."""
    return {int(instr[1]), int(instr[2])} if instr[0] == 100 else {int(instr[1])}


def analyze_liveness(instructions: List[Tuple]):
    """Backward liveness pass. Returns (live_instructions, dead_count, live_ratio)."""
    if not instructions:
        return [], 0, 1.0

    live_regs: Set[int] = {int(instructions[-1][3])}
    live_mask = [False] * len(instructions)

    for i in range(len(instructions) - 1, -1, -1):
        dest = int(instructions[i][3])
        if dest in live_regs:
            live_mask[i] = True
            live_regs.remove(dest)
            live_regs.update(_sources(instructions[i]))

    live  = [ins for ins, keep in zip(instructions, live_mask) if keep]
    dead  = len(instructions) - len(live)
    ratio = len(live) / len(instructions)
    return live, dead, ratio


def simplify_rule(instructions: List[Tuple]) -> List[Tuple]:
    live, _, _ = analyze_liveness(instructions)
    return live


def get_dead_code_ratio(instructions: List[Tuple]) -> float:
    if not instructions:
        return 0.0
    _, _, ratio = analyze_liveness(instructions)
    return 1.0 - ratio


def _genome_rules(genome):
    return [genome.elite_rule, genome.middle_rule, genome.bottom_rule]


def should_evaluate(genome, max_dead_ratio: float = 0.7) -> bool:
    rules = _genome_rules(genome)
    if not rules:
        return False
    return max(get_dead_code_ratio(rule) for rule in rules) <= max_dead_ratio


def simplify_genome(genome):
    from .genome import SymEvoGenome

    return SymEvoGenome(
        elite_rule=simplify_rule(genome.elite_rule),
        middle_rule=simplify_rule(genome.middle_rule),
        bottom_rule=simplify_rule(genome.bottom_rule),
        schedules=copy.deepcopy(getattr(genome, "schedules", {})),
        elite_threshold=getattr(genome, "elite_threshold", 0.2),
        middle_threshold=getattr(genome, "middle_threshold", 0.7),
    )


class DeadCodeStats:
    """Accumulate dead-code statistics during evolution."""

    def __init__(self):
        self.total_instructions = 0
        self.total_dead         = 0
        self.total_analyzed     = 0

    def record(self, genome):
        rules = _genome_rules(genome)
        self.total_analyzed     += 1
        for rule in rules:
            _, dead, _ = analyze_liveness(rule)
            self.total_instructions += len(rule)
            self.total_dead += dead

    @property
    def avg_dead_ratio(self) -> float:
        if self.total_instructions == 0:
            return 0.0
        return self.total_dead / self.total_instructions
