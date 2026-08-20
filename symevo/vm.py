"""Virtual machine for executing evolved candidate rules."""

import numpy as np
from .genome import NUM_REGISTERS, OpCodes, SymEvoGenome

_ADAPTIVE_OPS = {OpCodes.MUL_ADAPTIVE, OpCodes.MUL_MASK_ADAPTIVE}


class SymEvoVM:
    """Execute an instruction sequence on candidate-building registers with adaptive schedules."""

    def __init__(self, n_registers=NUM_REGISTERS):
        self.n_registers = n_registers

    def eval_schedule(self, schedule_config: dict, epoch_ratio: float) -> float:
        """Evaluate a schedule at the given epoch_ratio (0 to 1).

        Args:
            schedule_config: Dict with 'type' and 'params' keys
            epoch_ratio: Current optimization progress (0 = start, 1 = end)

        Returns:
            Scheduled value at this epoch
        """
        if not schedule_config:
            return 1.0

        sched_type = schedule_config.get('type', 'constant')
        params = schedule_config.get('params', {})

        # Clamp epoch_ratio to [0, 1]
        t = np.clip(epoch_ratio, 0.0, 1.0)

        try:
            if sched_type == 'constant':
                return float(params.get('value', 1.0))

            elif sched_type == 'linear_decay':
                initial = float(params.get('initial', 1.0))
                final = float(params.get('final', 0.5))
                return initial + (final - initial) * t

            elif sched_type == 'linear_growth':
                initial = float(params.get('initial', 0.5))
                final = float(params.get('final', 1.0))
                return initial + (final - initial) * t

            elif sched_type == 'exp_decay':
                initial = float(params.get('initial', 1.0))
                final = float(params.get('final', 0.1))
                rate = float(params.get('rate', 2.0))
                return final + (initial - final) * np.exp(-rate * t)

            elif sched_type == 'brownian':
                base = float(params.get('base', 1.0))
                variance = float(params.get('variance', 0.3))
                return base + np.random.normal(0, variance)

            elif sched_type == 'sqrt_decay':
                initial = float(params.get('initial', 1.0))
                final = float(params.get('final', 0.5))
                return initial - (initial - final) * np.sqrt(t)

            else:
                return 1.0
        except Exception:
            return 1.0

    def execute_rule(self, instructions, context):
        """Run instructions and return the value of the last-written register."""
        dim = context.get('dim', 10)
        regs = np.zeros((self.n_registers, dim))
        x    = context.get('current_pos', np.zeros(dim))

        regs[OpCodes.DIR_TO_BEST]   = context.get('gbest',      np.zeros(dim)) - x
        regs[OpCodes.DIR_TO_BETTER] = context.get('better_pop', np.zeros(dim)) - x
        regs[OpCodes.DIR_TO_WORSE]  = context.get('worst_pop',  np.zeros(dim)) - x
        regs[OpCodes.DIR_TO_MEAN]   = context.get('mean_pop',   np.zeros(dim)) - x
        regs[OpCodes.DIR_RAND_DIFF] = context.get('rand1', np.zeros(dim)) - context.get('rand2', np.zeros(dim))
        regs[OpCodes.DIR_HIST]      = context.get('hist_pop',   np.zeros(dim)) - x
        regs[OpCodes.X_SELF]        = x

        sf        = context.get('scale_factor', 1.0)
        epoch_ratio = context.get('epoch_ratio', 0.5)  # Progress through optimization
        schedules = context.get('schedules', {})
        last_dest = 20

        for instr in instructions:
            op    = instr[0]
            src1  = int(instr[1])
            src2  = int(instr[2])
            dest  = int(instr[3])
            param = instr[4] if len(instr) > 4 else 1.0
            sched_id = instr[5] if len(instr) > 5 else None
            a, b  = regs[src1], regs[src2]

            try:
                if   op == OpCodes.ADD:
                    result = a + b
                elif op == OpCodes.MUL_CONST:
                    result = a * param
                elif op == OpCodes.MUL_RAND:
                    result = a * np.random.random() * param
                elif op == OpCodes.MUL_SF:
                    result = a * sf * param
                elif op == OpCodes.MUL_MASK:
                    mask_prob = float(np.clip(param, 0.0, 1.0))
                    result = a * (np.random.random(dim) < mask_prob).astype(float)
                elif op == OpCodes.MUL_ADAPTIVE:
                    # Adaptive scale factor from schedule
                    if sched_id not in schedules:
                        raise ValueError(f"Missing schedule reference: {sched_id!r}")
                    sched_config = schedules[sched_id]
                    adaptive_scale = self.eval_schedule(sched_config, epoch_ratio)
                    result = a * adaptive_scale * param
                elif op == OpCodes.MUL_MASK_ADAPTIVE:
                    # Adaptive mask probability from schedule
                    if sched_id not in schedules:
                        raise ValueError(f"Missing schedule reference: {sched_id!r}")
                    sched_config = schedules[sched_id]
                    adaptive_prob = self.eval_schedule(sched_config, epoch_ratio) * param
                    adaptive_prob = float(np.clip(adaptive_prob, 0.0, 1.0))
                    result = a * (np.random.random(dim) < adaptive_prob).astype(float)
                elif op == OpCodes.NEG:
                    result = -a
                else:
                    raise ValueError(f"Unknown opcode: {op}")

                regs[dest] = np.clip(result, -1e10, 1e10)
                last_dest  = dest
            except Exception as exc:
                raise RuntimeError(f"Failed to execute VM instruction {instr}") from exc

        return regs[last_dest]

    def _select_rule(self, genome, context):
        rank_percentile = float(context.get('rank_percentile', 0.5))
        if rank_percentile < genome.elite_threshold:
            return genome.elite_rule
        if rank_percentile < genome.middle_threshold:
            return genome.middle_rule
        return genome.bottom_rule

    def execute(self, genome: SymEvoGenome, context) -> np.ndarray:
        """Return the raw evolved candidate position."""
        schedules = genome.schedules or {}
        rules = [genome.elite_rule, genome.middle_rule, genome.bottom_rule]
        missing = set()
        for rule in rules:
            for instr in rule:
                if instr[0] in _ADAPTIVE_OPS:
                    sched_id = instr[5] if len(instr) > 5 else None
                    if sched_id not in schedules:
                        missing.add(sched_id)
        missing = sorted(missing, key=lambda item: "" if item is None else str(item))
        if missing:
            raise ValueError(f"Invalid genome: missing schedule reference(s): {missing}")
        context['schedules'] = genome.schedules  # Pass schedules to execute_rule
        return self.execute_rule(self._select_rule(genome, context), context)
