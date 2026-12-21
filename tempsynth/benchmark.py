"""Repeatable, provenance-bound measurement of TEMP candidate execution.

This harness measures execution latency, Python-traced peak allocations and
serialized checkpoint size. Information retention is supplied by a separate
task-specific evaluator because TEMP cannot infer what information matters.
"""
from __future__ import annotations

import gc
import platform
import statistics
import sys
import time
import tracemalloc
from typing import Callable, Sequence

from .composition import EvaluatorRegistry, ExecutionContext, canonical_bytes, digest
from .evolution import EvolutionError, ResourceMeasurement
from .synthesis import CandidateProposal, ExperimentCase


InformationRetentionOracle = Callable[[CandidateProposal, Sequence[ExperimentCase]], int]


def benchmark_candidate(
    proposal: CandidateProposal,
    cases: Sequence[ExperimentCase],
    evaluators: EvaluatorRegistry,
    *,
    measurement_id: str,
    information_retention: InformationRetentionOracle,
    context: ExecutionContext | None = None,
    warmup_runs: int = 2,
    repetitions: int = 7,
) -> ResourceMeasurement:
    """Measure a candidate on fixed cases; report median suite latency and peak allocations."""
    if not isinstance(proposal, CandidateProposal):
        raise EvolutionError("proposal must be a CandidateProposal")
    if not isinstance(evaluators, EvaluatorRegistry):
        raise EvolutionError("evaluators must be an EvaluatorRegistry")
    if not isinstance(cases, (tuple, list)) or not cases:
        raise EvolutionError("at least one fixed ExperimentCase is required")
    if any(not isinstance(case, ExperimentCase) for case in cases):
        raise EvolutionError("cases must contain only ExperimentCase values")
    if not isinstance(measurement_id, str) or not measurement_id.strip():
        raise EvolutionError("measurement_id must be non-empty text")
    if not callable(information_retention):
        raise EvolutionError("an independent task-specific information-retention oracle is required")
    if not isinstance(warmup_runs, int) or isinstance(warmup_runs, bool) or not 0 <= warmup_runs <= 20:
        raise EvolutionError("warmup_runs must be between 0 and 20")
    if not isinstance(repetitions, int) or isinstance(repetitions, bool) or not 1 <= repetitions <= 1000:
        raise EvolutionError("repetitions must be between 1 and 1000")
    if context is not None and not isinstance(context, ExecutionContext):
        raise EvolutionError("context must be an ExecutionContext or null")

    graph = proposal.graph
    for _ in range(warmup_runs):
        for case in cases:
            graph.execute(case.external_inputs, evaluators, context=context)

    durations = []
    peak_memory = 0
    checkpoint_bytes = 0
    for _ in range(repetitions):
        gc.collect()
        tracemalloc.start()
        start = time.perf_counter_ns()
        last_execution = None
        try:
            for case in cases:
                last_execution = graph.execute(
                    case.external_inputs, evaluators, context=context,
                )
            elapsed = time.perf_counter_ns() - start
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        durations.append(elapsed)
        peak_memory = max(peak_memory, peak)
        if last_execution is None:
            raise EvolutionError("benchmark did not execute any cases")
        checkpoint_bytes = max(
            checkpoint_bytes,
            len(last_execution.checkpoint().serialize()),
        )

    retained = information_retention(proposal, tuple(cases))
    if not isinstance(retained, int) or isinstance(retained, bool) or not 0 <= retained <= 1_000_000:
        raise EvolutionError("information-retention oracle must return integer ppm in [0, 1,000,000]")

    environment = {
        "schema": "tempsynth.benchmark-environment.v1",
        "python_implementation": platform.python_implementation(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "method": "median-suite-latency/per-repetition-tracemalloc-peak/checkpoint-serialized-bytes-v1",
        "warmup_runs": warmup_runs,
        "repetitions": repetitions,
        "case_ids": [case.case_id for case in cases],
        "graph_fingerprint": graph.fingerprint,
    }
    return ResourceMeasurement(
        candidate_id=proposal.candidate_id,
        measurement_id=measurement_id,
        environment_digest=digest(environment),
        method=environment["method"],
        latency_ns=int(statistics.median(durations)),
        peak_memory_bytes=peak_memory,
        information_retained_ppm=retained,
        recovery_cost_bytes=checkpoint_bytes,
    )


__all__ = ["benchmark_candidate", "InformationRetentionOracle"]
