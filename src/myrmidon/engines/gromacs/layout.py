"""How a GROMACS run divides the cores it is given: as many MPI ranks as its atoms can use, the
rest as OpenMP threads, a rank count its domain decomposition can factor."""

from __future__ import annotations

import math
from collections.abc import Mapping

from myrmidon.config import PartitionCompute
from myrmidon.core.simulation import Stage
from myrmidon.core.validation import Precondition
from myrmidon.engines.reading import Reading
from myrmidon.engines.registry import Layout
from myrmidon.knowledge.catalog import load


def fact_number(facts: Mapping, key: str) -> Reading[float | None]:
    """A finite numeric fact, preserving unread values separately from absent facts."""
    found = facts.get(key)
    value = getattr(found, "value", found)
    read = Reading(None)
    if value is None:
        return read
    try:
        number = float(str(value).split()[0])
        if not math.isfinite(number):
            raise ValueError("non-finite number")
        read.value = number
    except (ValueError, IndexError):
        read.skip(key, str(value), "invalid numeric fact")
    return read


def smooth_at_most(n: int, primes: list[int]) -> int:
    """The largest count not above ``n`` that factors entirely into ``primes``."""
    for candidate in range(max(1, n), 0, -1):
        left = candidate
        for prime in primes:
            while left % prime == 0:
                left //= prime
        if left == 1:
            return candidate
    return 1


def layout_facts(inputs: Mapping, stage=None) -> Reading[dict]:
    """What a classical run's layout reads from its inputs: its atoms, and its integrator; a
    batch minimising frames is one driver process, however many atoms it holds."""
    from myrmidon.core.contracts import lookup
    from myrmidon.engines.gromacs.run import frame_batch, run_input_held
    from myrmidon.engines.gromacs.system import atom_count

    if stage is not None and stage.kind == "energy_minimization" and frame_batch(stage):
        return Reading({"integrator": "l-bfgs"})
    facts: dict = {}
    reading = Reading(facts)
    if inputs.get("tpr") is not None:
        held = run_input_held(inputs["tpr"])
        reading.unread.extend(held.unread)
        for key, field in (("atoms", "natoms"), ("integrator", "integrator")):
            if field in held.value:
                facts[key] = held.value[field]
    if inputs.get("structure") is not None:
        found = atom_count(inputs["structure"])
        reading.unread.extend(found.unread)
        if found.value is not None:
            facts["atoms"] = found.value
    if inputs.get("mdp") is not None:
        facts["integrator"] = lookup("mdp", inputs["mdp"], "integrator")
    return reading


def gpu_layout(stage: Stage, node: PartitionCompute, facts: Mapping) -> Layout:
    """Check the requested ranks against one node and the decomposition rules."""
    profile = node.gpu
    ranks = stage.gpus * profile.ranks_per_gpu
    threads = profile.threads_per_rank
    rules = load("gromacs").decomposition
    integrator = getattr(facts.get("integrator"), "value", facts.get("integrator"))
    why = f"{stage.gpus} GPU(s), {ranks} ranks of {threads} threads"
    problem = ""
    if stage.kind != "molecular_dynamics":
        problem = f"GPU launch is unavailable for {stage.kind}"
    elif stage.gpus > node.gpus_per_node or ranks * threads > node.cores_per_node:
        problem = f"a node has {node.gpus_per_node} GPU(s) and {node.cores_per_node} cores"
    elif ranks > 1 and integrator in rules["single_rank_integrators"]:
        problem = f"{integrator} takes one rank"
    elif smooth_at_most(ranks, rules["dd_primes"]) != ranks:
        problem = f"the rank count must factor into {rules['dd_primes']}"
    return Layout(ranks, threads, why=why, findings=(Precondition(
        id="STAGE_LAYOUT_CAPACITY", message=f"{why}: {problem}",
        suggestion="revise the GPU count or the machine profile"),) if problem else ())


def resolve_layout(cores: int, facts: Mapping) -> Layout:
    """``cores`` as ranks and threads: every core a rank up to the atoms-per-rank floor, the
    rest folded into threads (``-ntomp``); one rank for a minimiser that runs on one."""
    rules = load("gromacs").decomposition
    if str(getattr(facts.get("integrator"), "value", facts.get("integrator"))) in (
            rules.get("single_rank_integrators") or []):
        return Layout(1, cores, why=f"one rank of {cores} threads: the integrator runs on one")
    reading = fact_number(facts, "atoms")
    atoms = reading.value
    source = ", ".join(getattr(facts.get("atoms"), "read", []) or []) or "layout facts"
    findings = tuple(reading.findings(source))
    floor = rules.get("atoms_per_rank", 500)
    most = max(1, int(atoms // floor)) if atoms else cores
    allowed = [t for t in rules.get("thread_counts", [1]) if cores % t == 0] or [1]
    threads = next((t for t in allowed if cores // t <= most), allowed[-1])
    ranks = smooth_at_most(cores // threads, rules.get("dd_primes", [2, 3, 5, 7]))
    why = (f"{ranks} ranks of {threads} thread(s) on {cores} cores"
           + (f": {int(atoms)} atoms use about one rank per {floor}" if atoms else ""))
    return Layout(ranks, threads, why=why, findings=findings)
