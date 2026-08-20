"""Canonical genotype identity, executable identity, and score checks."""

from __future__ import annotations

import copy
import hashlib
import json
from enum import IntEnum
from typing import Any, Dict


# Version-1 fingerprint namespace. Its value is retained because it is part of
# the recorded g-star genome and phenotype hashes; user-facing terminology is
# "rank-conditioned" throughout the repository.
_FINGERPRINT_KIND_V1 = "hierarchical"


def _canonical_value(value: Any) -> Any:
    if isinstance(value, IntEnum):
        return int(value)
    if isinstance(value, dict):
        return {
            str(key): _canonical_value(value[key])
            for key in sorted(value, key=lambda item: str(item))
        }
    if isinstance(value, (list, tuple)):
        return [_canonical_value(item) for item in value]
    if isinstance(value, float):
        return 0.0 if value == 0.0 else float(value)
    return value


def canonical_genome_payload(genome) -> Dict[str, Any]:
    """Return a stable representation of the complete stored genotype."""
    schedules = _canonical_value(copy.deepcopy(getattr(genome, "schedules", {}) or {}))
    return {
        "kind": _FINGERPRINT_KIND_V1,
        "elite_rule": _canonical_value(genome.elite_rule),
        "middle_rule": _canonical_value(genome.middle_rule),
        "bottom_rule": _canonical_value(genome.bottom_rule),
        "schedules": schedules,
        "elite_threshold": float(genome.elite_threshold),
        "middle_threshold": float(genome.middle_threshold),
    }


def genome_fingerprint(genome) -> str:
    """Hash the complete genotype for exact provenance and stale-score checks."""
    payload = json.dumps(
        canonical_genome_payload(genome),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


_ADAPTIVE_OP_VALUES = {304, 305}


def _canonicalize_schedule_refs(rules, schedules):
    """Alpha-rename referenced schedules and discard unreferenced schedules."""
    ref_map = {}
    canonical_schedules = {}
    canonical_rules = []

    for rule in rules:
        canonical_rule = []
        for instruction in rule or []:
            normalized = list(instruction)
            op_value = int(normalized[0]) if normalized else None
            if op_value in _ADAPTIVE_OP_VALUES:
                source_id = normalized[5] if len(normalized) > 5 else None
                if source_id not in ref_map:
                    canonical_id = f"schedule_{len(ref_map)}"
                    ref_map[source_id] = canonical_id
                    if source_id in schedules:
                        schedule = copy.deepcopy(schedules[source_id])
                    else:
                        schedule = {"missing_schedule": True}
                    canonical_schedules[canonical_id] = _canonical_value(schedule)
                while len(normalized) <= 5:
                    normalized.append(None)
                normalized[5] = ref_map[source_id]
            canonical_rule.append(_canonical_value(tuple(normalized)))
        canonical_rules.append(canonical_rule)

    return canonical_rules, canonical_schedules


def canonical_phenotype_payload(genome) -> Dict[str, Any]:
    """Return the pruned, schedule-name-invariant executable phenotype."""
    from .dead_code import simplify_genome

    executable = simplify_genome(genome)
    schedules = copy.deepcopy(getattr(executable, "schedules", {}) or {})
    rules, active_schedules = _canonicalize_schedule_refs(
        [
            executable.elite_rule,
            executable.middle_rule,
            executable.bottom_rule,
        ],
        schedules,
    )
    return {
        "kind": _FINGERPRINT_KIND_V1,
        "elite_rule": rules[0],
        "middle_rule": rules[1],
        "bottom_rule": rules[2],
        "schedules": active_schedules,
        "elite_threshold": float(executable.elite_threshold),
        "middle_threshold": float(executable.middle_threshold),
    }


def phenotype_fingerprint(genome) -> str:
    """Hash only behaviorally relevant instructions, thresholds, and schedules."""
    payload = json.dumps(
        canonical_phenotype_payload(genome),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def clone_genome(genome):
    """Create an ownership boundary before attaching fitness to a genome."""
    return copy.deepcopy(genome)


def assert_fresh_individual(individual: Dict[str, Any]) -> None:
    expected = individual.get("genome_hash")
    if not expected:
        raise RuntimeError("Evaluated individual is missing genome_hash provenance")
    actual = genome_fingerprint(individual["genome"])
    if actual != expected:
        raise RuntimeError(
            "Stale fitness detected: stored genome changed after evaluation "
            f"({expected[:12]} != {actual[:12]})"
        )
