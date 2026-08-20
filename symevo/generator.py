"""Genome generation, mutation, crossover, and serialization."""

import copy
import random
import numpy as np
from .genome import (
    OpCodes, SymEvoGenome,
    INPUT_REGISTERS, SCRATCH_REGISTERS, SCHEDULE_TYPES,
    OP_CODES, OP_TYPES, INPUT_NAMES, OP_NAMES,
)

_ALL_REGS = INPUT_REGISTERS + SCRATCH_REGISTERS
_SCALE_COEFFICIENTS = [
    -2.0, -1.5, -1.0, -0.8, -0.5, -0.3, -0.2, -0.1,
    0.01, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8,
    1.0, 1.2, 1.5, 2.0,
]
_MASK_PROBABILITIES = [0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]
_MASK_OPS = {OpCodes.MUL_MASK, OpCodes.MUL_MASK_ADAPTIVE}
_ADAPTIVE_OPS = {OpCodes.MUL_ADAPTIVE, OpCodes.MUL_MASK_ADAPTIVE}


class SymEvoGenerator:
    """Generate, mutate, crossover, and serialize rank-conditioned genomes."""

    def __init__(self, min_rule_len: int = 3, max_rule_len: int = 8):
        self.min_rule_len = min_rule_len
        self.max_rule_len = max_rule_len

    def _rand_src(self, available):
        if random.random() < 0.5:
            return random.choice(INPUT_REGISTERS)
        scratch = [r for r in available if r >= 20]
        return random.choice(scratch) if scratch else random.choice(INPUT_REGISTERS)

    def _rand_scale(self) -> float:
        if random.random() < 0.85:
            return random.choice(_SCALE_COEFFICIENTS)
        sign = -1.0 if random.random() < 0.35 else 1.0
        return sign * random.uniform(0.01, 2.0)

    def _rand_mask_prob(self) -> float:
        if random.random() < 0.85:
            return random.choice(_MASK_PROBABILITIES)
        return random.uniform(0.02, 0.95)

    def _rand_param(self, op) -> float:
        return self._rand_mask_prob() if op in _MASK_OPS else self._rand_scale()

    def _clamp_param(self, op, value) -> float:
        if op in _MASK_OPS:
            return float(np.clip(abs(float(value)), 0.01, 1.0))
        v = float(np.clip(float(value), -2.0, 2.0))
        if -0.01 < v < 0.01:
            return 0.01 if v >= 0.0 else -0.01
        return v

    def _rand_schedule_id(self, schedules):
        if schedules:
            return random.choice(list(schedules.keys()))
        return None

    def _new_schedule_id(self, schedules: dict) -> str:
        idx = 0
        while f"sched_{idx}" in schedules:
            idx += 1
        return f"sched_{idx}"

    def _add_random_schedule(self, schedules: dict) -> str:
        sched_id = self._new_schedule_id(schedules)
        sched_type = random.choice(list(SCHEDULE_TYPES.keys()))
        schedules[sched_id] = {'type': sched_type, 'params': self._rand_schedule_params(sched_type)}
        return sched_id

    def _rand_op(self, schedules=None):
        op = random.choice(OP_CODES)
        if op in _ADAPTIVE_OPS:
            if schedules is None:
                return random.choice([candidate for candidate in OP_CODES if candidate not in _ADAPTIVE_OPS])
            if not schedules:
                self._add_random_schedule(schedules)
        return op

    def _valid_schedule_id(self, schedules: dict, preferred=None):
        if preferred in schedules:
            return preferred
        if schedules is None:
            return None
        if not schedules:
            return self._add_random_schedule(schedules)
        return self._rand_schedule_id(schedules)

    def _schedule_refs_in_rule(self, rule):
        refs = set()
        for instr in rule or []:
            if instr and instr[0] in _ADAPTIVE_OPS:
                refs.add(instr[5] if len(instr) > 5 else None)
        return refs

    def _schedule_refs_in_rules(self, rules):
        refs = set()
        for rule in rules:
            refs.update(self._schedule_refs_in_rule(rule))
        return refs

    def _schedule_refs_in_genome(self, genome):
        return self._schedule_refs_in_rules(
            [genome.elite_rule, genome.middle_rule, genome.bottom_rule]
        )

    def _remap_schedule_refs(self, rule, ref_map):
        remapped = []
        for instr in rule or []:
            if instr and instr[0] in _ADAPTIVE_OPS and len(instr) > 5 and instr[5] in ref_map:
                remapped.append(tuple(list(instr[:5]) + [ref_map[instr[5]]] + list(instr[6:])))
            else:
                remapped.append(tuple(instr))
        return remapped

    def _copy_parent_with_schedules(self, parent, child_schedules):
        ref_map = {}
        for sched_id, config in (parent.schedules or {}).items():
            if sched_id not in child_schedules:
                ref_map[sched_id] = sched_id
                child_schedules[sched_id] = copy.deepcopy(config)
            elif child_schedules[sched_id] == config:
                ref_map[sched_id] = sched_id
            else:
                new_id = self._new_schedule_id(child_schedules)
                ref_map[sched_id] = new_id
                child_schedules[new_id] = copy.deepcopy(config)
        return (
            self._remap_schedule_refs(parent.elite_rule, ref_map),
            self._remap_schedule_refs(parent.middle_rule, ref_map),
            self._remap_schedule_refs(parent.bottom_rule, ref_map),
        )

    def validate_schedule_references(self, genome) -> None:
        schedules = getattr(genome, "schedules", {}) or {}
        missing = sorted(
            (ref for ref in self._schedule_refs_in_genome(genome) if ref not in schedules),
            key=lambda item: "" if item is None else str(item),
        )
        if missing:
            raise ValueError(f"Invalid genome: missing schedule reference(s): {missing}")

    def _rand_instr(self, available=None, schedules=None):
        if available is None:
            available = _ALL_REGS
        op = self._rand_op(schedules)
        dest = random.choice(SCRATCH_REGISTERS)
        op_type = OP_TYPES[op]
        if op_type == 'binary':
            return (op, random.choice(_ALL_REGS), random.choice(_ALL_REGS), dest)
        if op_type == 'scaling':
            instr = (op, random.choice(_ALL_REGS), 0, dest, self._rand_param(op))
            if op in _ADAPTIVE_OPS:
                sched_id = self._valid_schedule_id(schedules)
                instr = instr + (sched_id,)
            return instr
        return (op, random.choice(_ALL_REGS), 0, dest)

    def generate_rule(self, min_len=None, max_len=None, schedules=None):
        min_len = min_len or self.min_rule_len
        max_len = max_len or self.max_rule_len
        available = list(INPUT_REGISTERS)
        instrs = []
        for _ in range(random.randint(min_len, max_len)):
            op = self._rand_op(schedules)
            dest = random.choice(SCRATCH_REGISTERS)
            op_type = OP_TYPES[op]
            if op_type == 'binary':
                instr = (op, self._rand_src(available), self._rand_src(available), dest)
            elif op_type == 'scaling':
                instr = (op, self._rand_src(available), 0, dest, self._rand_param(op))
                if op in _ADAPTIVE_OPS:
                    sched_id = self._valid_schedule_id(schedules)
                    instr = instr + (sched_id,)
            else:
                instr = (op, self._rand_src(available), 0, dest)
            instrs.append(instr)
            if dest not in available:
                available.append(dest)
        return instrs

    def generate_random_genome(self) -> SymEvoGenome:
        schedules = self._rand_schedules_pool()
        return self._ensure_rule_diversity(SymEvoGenome(
            elite_rule=self.generate_rule(schedules=schedules),
            middle_rule=self.generate_rule(schedules=schedules),
            bottom_rule=self.generate_rule(schedules=schedules),
            schedules=schedules,
        ))

    def _rand_schedules_pool(self) -> dict:
        schedules = {}
        for i in range(random.randint(0, 2)):
            self._add_random_schedule(schedules)
        return schedules

    def _rand_schedule_params(self, sched_type: str) -> dict:
        if sched_type == 'constant':
            return {'value': random.uniform(0.3, 1.5)}
        if sched_type == 'linear_decay':
            initial = random.uniform(0.5, 1.5)
            final = random.uniform(0.1, 0.5)
            return {'initial': initial, 'final': min(final, initial)}
        if sched_type == 'linear_growth':
            initial = random.uniform(0.1, 0.5)
            final = random.uniform(0.5, 1.5)
            return {'initial': initial, 'final': max(final, initial)}
        if sched_type == 'exp_decay':
            return {
                'initial': random.uniform(0.5, 1.5),
                'final': random.uniform(0.05, 0.3),
                'rate': random.uniform(1.0, 5.0),
            }
        if sched_type == 'brownian':
            return {'base': random.uniform(0.3, 1.5), 'variance': random.uniform(0.1, 0.5)}
        if sched_type == 'sqrt_decay':
            initial = random.uniform(0.5, 1.5)
            final = random.uniform(0.1, 0.5)
            return {'initial': initial, 'final': min(final, initial)}
        return {}

    def mutate(self, genome: SymEvoGenome) -> SymEvoGenome:
        self.validate_schedule_references(genome)
        rules = [list(genome.elite_rule), list(genome.middle_rule), list(genome.bottom_rule)]
        mutated_schedules = self._mutate_schedules(copy.deepcopy(genome.schedules or {}), rules)
        action = random.choice([
            'mutate_elite', 'mutate_middle', 'mutate_bottom',
            'swap_rules', 'copy_rule', 'thresholds'
        ])

        if action.startswith('mutate_'):
            idx = {'mutate_elite': 0, 'mutate_middle': 1, 'mutate_bottom': 2}[action]
            rules[idx] = self._mutate_rule(rules[idx], mutated_schedules)
        elif action == 'swap_rules':
            a, b = random.sample(range(3), 2)
            rules[a], rules[b] = rules[b], rules[a]
        elif action == 'copy_rule':
            src, dst = random.sample(range(3), 2)
            rules[dst] = list(rules[src])

        elite_threshold = float(genome.elite_threshold)
        middle_threshold = float(genome.middle_threshold)
        if action == 'thresholds':
            elite_threshold = float(np.clip(elite_threshold + random.uniform(-0.05, 0.05), 0.05, 0.4))
            middle_threshold = float(np.clip(middle_threshold + random.uniform(-0.08, 0.08),
                                             elite_threshold + 0.1, 0.9))

        child = self._ensure_rule_diversity(SymEvoGenome(
            elite_rule=rules[0],
            middle_rule=rules[1],
            bottom_rule=rules[2],
            schedules=mutated_schedules,
            elite_threshold=elite_threshold,
            middle_threshold=middle_threshold,
        ))
        self.validate_schedule_references(child)
        return child

    def _mutate_schedules(self, schedules: dict, rules=None) -> dict:
        if random.random() < 0.4 and len(schedules) < 3:
            self._add_random_schedule(schedules)
        if random.random() < 0.3 and len(schedules) > 0:
            referenced = self._schedule_refs_in_rules(rules or [])
            deletable = [sched_id for sched_id in schedules if sched_id not in referenced]
            if deletable:
                del schedules[random.choice(deletable)]
        if random.random() < 0.6 and schedules:
            sched_id = random.choice(list(schedules.keys()))
            sched = schedules[sched_id]
            if random.random() < 0.5:
                new_type = random.choice(list(SCHEDULE_TYPES.keys()))
                schedules[sched_id] = {'type': new_type, 'params': self._rand_schedule_params(new_type)}
            else:
                for key in sched['params']:
                    if random.random() < 0.3:
                        sched['params'][key] = float(np.clip(
                            sched['params'][key] * random.uniform(0.7, 1.4), 0.01, 10.0
                        ))
        return schedules

    def _mutate_rule(self, rule, schedules=None):
        if not rule:
            return self.generate_rule(schedules=schedules)
        mut = random.choice(['modify_arg', 'modify_const', 'modify_op', 'insert', 'delete', 'randomize'])
        if mut == 'modify_arg':
            idx = random.randint(0, len(rule) - 1)
            instr = list(rule[idx])
            tp = OP_TYPES.get(instr[0])
            if tp == 'binary':
                c = random.randint(0, 2)
                if c == 0:
                    instr[1] = random.choice(_ALL_REGS)
                elif c == 1:
                    instr[2] = random.choice(_ALL_REGS)
                else:
                    instr[3] = random.choice(SCRATCH_REGISTERS)
            else:
                if random.random() < 0.5:
                    instr[1] = random.choice(_ALL_REGS)
                else:
                    instr[3] = random.choice(SCRATCH_REGISTERS)
            rule[idx] = tuple(instr)
        elif mut == 'modify_const':
            idxs = [i for i, ins in enumerate(rule) if len(ins) > 4 and OP_TYPES.get(ins[0]) == 'scaling']
            if idxs:
                idx = random.choice(idxs)
                instr = list(rule[idx])
                v = self._rand_param(instr[0]) if random.random() < 0.15 else instr[4] * random.uniform(0.7, 1.4)
                if instr[0] not in _MASK_OPS and random.random() < 0.1:
                    v = -v
                instr[4] = self._clamp_param(instr[0], v)
                rule[idx] = tuple(instr)
        elif mut == 'modify_op':
            idx = random.randint(0, len(rule) - 1)
            old = rule[idx]
            old_tp = OP_TYPES.get(old[0])
            new_op = self._rand_op(schedules)
            new_tp = OP_TYPES[new_op]
            if new_tp == 'binary':
                src2 = old[2] if old_tp == 'binary' else random.choice(_ALL_REGS)
                rule[idx] = (new_op, old[1], src2, old[3])
            elif new_tp == 'scaling':
                scale = self._clamp_param(new_op, old[4] if len(old) > 4 else self._rand_param(new_op))
                instr = (new_op, old[1], 0, old[3], scale)
                if new_op in _ADAPTIVE_OPS:
                    sched_id = self._valid_schedule_id(schedules, old[5] if len(old) > 5 else None)
                    instr = instr + (sched_id,)
                rule[idx] = instr
            else:
                rule[idx] = (new_op, old[1], 0, old[3])
        elif mut == 'insert' and len(rule) < self.max_rule_len:
            rule.insert(random.randint(0, len(rule)), self._rand_instr(schedules=schedules))
        elif mut == 'delete' and len(rule) > self.min_rule_len:
            rule.pop(random.randint(0, len(rule) - 1))
        elif mut == 'randomize':
            rule[random.randint(0, len(rule) - 1)] = self._rand_instr(schedules=schedules)
        return rule

    def crossover(self, g1: SymEvoGenome, g2: SymEvoGenome) -> SymEvoGenome:
        self.validate_schedule_references(g1)
        self.validate_schedule_references(g2)
        child_schedules = {}
        g1_rules = self._copy_parent_with_schedules(g1, child_schedules)
        g2_rules = self._copy_parent_with_schedules(g2, child_schedules)
        child = self._ensure_rule_diversity(SymEvoGenome(
            elite_rule=self._crossover_rule(g1_rules[0], g2_rules[0], child_schedules),
            middle_rule=self._crossover_rule(g1_rules[1], g2_rules[1], child_schedules),
            bottom_rule=self._crossover_rule(g1_rules[2], g2_rules[2], child_schedules),
            schedules=child_schedules,
            elite_threshold=random.choice([g1.elite_threshold, g2.elite_threshold]),
            middle_threshold=random.choice([g1.middle_threshold, g2.middle_threshold]),
        ))
        self.validate_schedule_references(child)
        return child

    def _crossover_rule(self, r1, r2, schedules=None):
        if not r1 or not r2:
            return list(r1 or r2)
        p1, p2 = random.randint(0, len(r1)), random.randint(0, len(r2))
        child = list(r1[:p1]) + list(r2[p2:])
        while len(child) < self.min_rule_len:
            child.append(self._rand_instr(schedules=schedules))
        return self._repair_rule_dependencies(child[:self.max_rule_len], schedules)

    def _repair_rule_dependencies(self, rule, schedules=None):
        """Keep scratch-register reads defined by earlier instructions.

        Missing scratch reads execute as zero in generated code.  Repairing them
        keeps genotype text closer to the actual update math and reduces
        accidental duplicate behavior.
        """
        repaired = []
        available = list(INPUT_REGISTERS)
        for raw in rule:
            instr = list(raw)
            if len(instr) < 4:
                instr = list(self._rand_instr(available=available))
            op = instr[0]
            op_type = OP_TYPES.get(op)
            if instr[3] not in SCRATCH_REGISTERS:
                instr[3] = random.choice(SCRATCH_REGISTERS)
            if op_type == 'binary':
                if instr[1] not in available:
                    instr[1] = random.choice(available)
                if instr[2] not in available:
                    instr[2] = random.choice(available)
            elif op_type in ('scaling', 'unary'):
                if instr[1] not in available:
                    instr[1] = random.choice(available)
            if op in _ADAPTIVE_OPS:
                instr = instr[:5] + [self._valid_schedule_id(schedules, instr[5] if len(instr) > 5 else None)]
            repaired.append(tuple(instr))
            if instr[3] not in available:
                available.append(instr[3])
        return repaired

    def _rules_equal(self, r1, r2) -> bool:
        return [tuple(instr) for instr in r1] == [tuple(instr) for instr in r2]

    def _ensure_rule_diversity(self, genome: SymEvoGenome) -> SymEvoGenome:
        """Avoid exact cloned rank bands while still allowing related rules."""
        rules = [
            list(genome.elite_rule),
            list(genome.middle_rule),
            list(genome.bottom_rule),
        ]
        schedules = copy.deepcopy(genome.schedules or {})
        rules = [
            self._repair_rule_dependencies(rules[0], schedules),
            self._repair_rule_dependencies(rules[1], schedules),
            self._repair_rule_dependencies(rules[2], schedules),
        ]
        for _ in range(3):
            changed = False
            for i in range(3):
                for j in range(i + 1, 3):
                    if self._rules_equal(rules[i], rules[j]):
                        rules[j] = self._mutate_rule(list(rules[j]), schedules)
                        changed = True
            if not changed:
                break
        for i in range(3):
            for j in range(i + 1, 3):
                if self._rules_equal(rules[i], rules[j]):
                    rules[j] = self.generate_rule(schedules=schedules)
        child = SymEvoGenome(
            elite_rule=rules[0],
            middle_rule=rules[1],
            bottom_rule=rules[2],
            schedules=schedules,
            elite_threshold=genome.elite_threshold,
            middle_threshold=genome.middle_threshold,
        )
        self.validate_schedule_references(child)
        return child

    def to_str(self, genome: SymEvoGenome) -> str:
        self.validate_schedule_references(genome)
        schedules_str = ""
        used = self._schedule_refs_in_genome(genome)
        if used:
            schedules_str = "\nSCHEDULES:\n"
            for sched_id, config in genome.schedules.items():
                if sched_id in used:
                    schedules_str += (
                        f"  {sched_id}: {config['type']} {config['params']}\n"
                    )
        return (
            f"\nELITE_RULE (<{genome.elite_threshold:.2f}): {self._rule_to_str(genome.elite_rule)}\n"
            f"MIDDLE_RULE (<{genome.middle_threshold:.2f}): {self._rule_to_str(genome.middle_rule)}\n"
            f"BOTTOM_RULE: {self._rule_to_str(genome.bottom_rule)}\n"
            f"{schedules_str}"
            "(candidate = rank-conditioned RULE(inputs),  x_new = candidate)\n"
        )

    def to_math(self, genome: SymEvoGenome) -> str:
        self.validate_schedule_references(genome)
        schedules_str = ""
        used = self._schedule_refs_in_genome(genome)
        if used:
            schedules_str = "\nSCHEDULES (epoch_ratio in [0,1]):\n"
            for sched_id, config in genome.schedules.items():
                if sched_id in used:
                    schedules_str += (
                        f"  {sched_id}: {config['type']} with {config['params']}\n"
                    )
        return (
            f"\n{schedules_str}"
            f"if rank < {genome.elite_threshold:.2f}: candidate = {self._rule_to_math(genome.elite_rule)}\n"
            f"elif rank < {genome.middle_threshold:.2f}: candidate = {self._rule_to_math(genome.middle_rule)}\n"
            f"else: candidate = {self._rule_to_math(genome.bottom_rule)}\n"
            "x_new = clip(candidate, lb, ub)\nif f(x_new) < f(x): x = x_new\n"
        )

    def _rule_to_str(self, rule) -> str:
        parts = []
        for instr in rule:
            op, s1, s2, d = instr[:4]
            param = instr[4] if len(instr) > 4 else ''
            a, b = INPUT_NAMES.get(s1, f't{s1}'), INPUT_NAMES.get(s2, f't{s2}')
            op_name = OP_NAMES.get(op, '?')
            if op in (300, 301, 302, 303):
                parts.append(f"t{d}={f'{param:.2f}' if param else ''}{op_name}{a}")
            elif op == OpCodes.MUL_ADAPTIVE:
                sched = f"@{instr[5]}" if len(instr) > 5 else ""
                parts.append(f"t{d}={param:.2f}{op_name}{sched}{a}")
            elif op == OpCodes.MUL_MASK_ADAPTIVE:
                sched = f"@{instr[5]}" if len(instr) > 5 else ""
                parts.append(f"t{d}={param:.2f}{op_name}{sched}{a}")
            elif op == 200:
                parts.append(f"t{d}=-{a}")
            elif op == 100:
                parts.append(f"t{d}={a}+{b}")
            else:
                parts.append(f"t{d}=op{op}({a})")
        return " -> ".join(parts)

    def _rule_to_math(self, rule) -> str:
        regs = dict(INPUT_NAMES)
        for instr in rule:
            op, s1, s2, d = instr[:4]
            param = instr[4] if len(instr) > 4 else 1.0
            a, b = regs.get(s1, f't{s1}'), regs.get(s2, f't{s2}')
            if op == OpCodes.ADD:
                regs[d] = f"({a}+{b})"
            elif op == OpCodes.MUL_CONST:
                regs[d] = f"{param:.2f}*{a}"
            elif op == OpCodes.MUL_RAND:
                regs[d] = f"U({param:.2f})*{a}"
            elif op == OpCodes.MUL_SF:
                regs[d] = f"SF*{param:.2f}*{a}"
            elif op == OpCodes.MUL_MASK:
                regs[d] = f"mask({param:.2f})*{a}"
            elif op == OpCodes.MUL_ADAPTIVE:
                sched = instr[5] if len(instr) > 5 else "1"
                regs[d] = f"{param:.2f}*sched({sched})*{a}"
            elif op == OpCodes.MUL_MASK_ADAPTIVE:
                sched = instr[5] if len(instr) > 5 else "1"
                regs[d] = f"mask({param:.2f}*sched({sched}))*{a}"
            elif op == OpCodes.NEG:
                regs[d] = f"(-{a})"
            else:
                regs[d] = f"op{op}({a})"
        return regs.get(rule[-1][3] if rule else 20, "0")
