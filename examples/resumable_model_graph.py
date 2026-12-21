"""Demonstrate E-CPU-style committed-operation replay without re-execution."""
from tempsynth.composition import (
    ComponentSpec, Connection, EvaluatorRegistry, ExecutionContext,
    ModelGraph, Port,
)


def build_graph():
    left = ComponentSpec(
        "left", "double", "1", (Port("value", "number"),),
        Port("value", "number"), {},
    )
    right = ComponentSpec(
        "right", "double", "1", (Port("value", "number"),),
        Port("value", "number"), {},
    )
    join = ComponentSpec(
        "join", "sum", "1",
        (Port("left", "number"), Port("right", "number")),
        Port("result", "number"), {},
    )
    return ModelGraph(
        (left, right, join),
        (Connection("left", "join", "left"), Connection("right", "join", "right")),
        name="recoverable-demo",
    )


def build_registry(counts):
    registry = EvaluatorRegistry()

    def double(config, inputs):
        counts["double"] = counts.get("double", 0) + 1
        return inputs["value"] * 2

    def add(config, inputs):
        counts["sum"] = counts.get("sum", 0) + 1
        return inputs["left"] + inputs["right"]

    registry.register("double", "1", double)
    registry.register("sum", "1", add)
    return registry


if __name__ == "__main__":
    context = ExecutionContext(
        source_refs=({"source_id": "fixture://model-input", "revision": 1,
                      "digest": "0" * 64, "scope": "synthetic",
                      "provenance": "manual-fixture"},),
        ground={"ground_id": "numeric-ground", "revision": 1, "digest": "1" * 64},
        intention={"intention_id": "combine-values", "revision": 1,
                   "task": "double two inputs and combine them",
                   "actions": [], "required_predicates": ["combined-value"]},
        resource_budget={"max_result_bytes": 10000},
    )
    inputs = {"left": {"value": 2}, "right": {"value": 3}}
    snapshots = []
    first_counts = {}
    graph = build_graph()
    first = graph.execute(
        inputs, build_registry(first_counts), context=context,
        checkpoint_sink=snapshots.append,
    )

    # Simulate a process restart after the first component commit.
    recovered_counts = {}
    recovered = graph.execute(
        inputs, build_registry(recovered_counts), context=context,
        checkpoint=snapshots[0],
    )
    print(f"committed_components_before_restart={len(snapshots[0].outputs)}")
    print(f"replayed_component_calls={recovered_counts}")
    print(f"result_before_restart={first.outputs['join']}")
    print(f"result_after_restart={recovered.outputs['join']}")
    print(f"checkpoint_sha256={snapshots[0].fingerprint}")
