"""Active synthesis of Boolean interpreters from source-linked observations.

The search space is a bounded declarative grammar (variables, constants,
NOT, AND, OR, XOR). Candidate expressions are data-only ASTs interpreted by
trusted code. Active queries are selected by disagreement across the remaining
candidate functions; no model-generated source code is executed.
"""
from __future__ import annotations

from dataclasses import dataclass
import itertools
import math
from typing import Any, Mapping, Sequence

from .external import value_digest


_OPERATORS = ("not", "and", "or", "xor")
_BINARY = {"and", "or", "xor"}


class BooleanSynthesisError(ValueError):
    """Invalid Boolean grammar, observation set, or synthesis budget."""


class NoConsistentModelError(BooleanSynthesisError):
    """No expression in the bounded grammar explains the observations."""


class AmbiguousModelError(BooleanSynthesisError):
    """The current observations do not uniquely identify each output function."""


def _bit(value: Any, label: str) -> int:
    if type(value) is not int or value not in (0, 1):
        raise BooleanSynthesisError(f"{label} must be integer bit 0 or 1")
    return value


def _state(value: Sequence[int], dimension: int) -> tuple[int, ...]:
    if not isinstance(value, (tuple, list)) or len(value) != dimension:
        raise BooleanSynthesisError("state has the wrong dimension")
    return tuple(_bit(item, "state bit") for item in value)


def evaluate_boolean_expression(
    expression: Mapping[str, Any],
    state: Sequence[int],
    *,
    max_depth: int = 32,
) -> int:
    """Evaluate one allowlisted data-only Boolean AST."""
    if not isinstance(expression, Mapping) or not isinstance(expression.get("op"), str):
        raise BooleanSynthesisError("expression must be an AST object with an op")
    if max_depth < 0:
        raise BooleanSynthesisError("expression exceeds maximum depth")
    op = expression["op"]
    if op == "var":
        if set(expression) != {"op", "index"}:
            raise BooleanSynthesisError("var node has unsupported fields")
        index = expression["index"]
        if type(index) is not int or not 0 <= index < len(state):
            raise BooleanSynthesisError("variable index is outside state dimension")
        return _bit(state[index], "variable")
    if op == "const":
        if set(expression) != {"op", "value"}:
            raise BooleanSynthesisError("const node has unsupported fields")
        return _bit(expression["value"], "constant")
    if op == "not":
        if set(expression) != {"op", "arg"}:
            raise BooleanSynthesisError("not node has unsupported fields")
        return 1 - evaluate_boolean_expression(
            expression["arg"], state, max_depth=max_depth - 1,
        )
    if op in _BINARY:
        if set(expression) != {"op", "left", "right"}:
            raise BooleanSynthesisError(f"{op} node has unsupported fields")
        left = evaluate_boolean_expression(
            expression["left"], state, max_depth=max_depth - 1,
        )
        right = evaluate_boolean_expression(
            expression["right"], state, max_depth=max_depth - 1,
        )
        if op == "and":
            return left & right
        if op == "or":
            return left | right
        return left ^ right
    raise BooleanSynthesisError(f"unsupported Boolean operator: {op!r}")


@dataclass(frozen=True)
class BooleanExpression:
    ast: Mapping[str, Any]
    truth_table: tuple[int, ...]
    node_count: int
    fingerprint: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "ast": dict(self.ast),
            "truth_table": list(self.truth_table),
            "node_count": self.node_count,
            "fingerprint": self.fingerprint,
        }


@dataclass(frozen=True)
class BooleanExpressionLibrary:
    dimension: int
    max_nodes: int
    operators: tuple[str, ...]
    expressions: tuple[BooleanExpression, ...]
    truncated: bool
    fingerprint: str

    def candidate_sets(
        self, observations: Mapping[tuple[int, ...], tuple[int, ...]],
    ) -> tuple[tuple[BooleanExpression, ...], ...]:
        normalized = _normalize_observations(observations, self.dimension)
        output_dimension = len(next(iter(normalized.values())))
        candidates = []
        for output_index in range(output_dimension):
            candidates.append(tuple(
                expression for expression in self.expressions
                if all(
                    expression.truth_table[_state_index(state, self.dimension)]
                    == output[output_index]
                    for state, output in normalized.items()
                )
            ))
        if any(not values for values in candidates):
            raise NoConsistentModelError("no grammar expression matches the observed transitions")
        return tuple(candidates)

    def to_dict(self, *, include_truth_tables: bool = False) -> dict[str, Any]:
        return {
            "schema": "tempsynth.boolean-expression-library.v1",
            "dimension": self.dimension,
            "max_nodes": self.max_nodes,
            "operators": list(self.operators),
            "expression_count": len(self.expressions),
            "truncated": self.truncated,
            "fingerprint": self.fingerprint,
            "expressions": [
                item.to_dict() if include_truth_tables else {
                    "ast": dict(item.ast),
                    "node_count": item.node_count,
                    "fingerprint": item.fingerprint,
                }
                for item in self.expressions
            ],
        }


@dataclass(frozen=True)
class BooleanQuerySelection:
    state: tuple[int, ...]
    information_score: float
    candidate_counts: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": list(self.state),
            "information_score": round(self.information_score, 12),
            "candidate_counts": list(self.candidate_counts),
        }


@dataclass(frozen=True)
class BooleanTransitionModel:
    dimension: int
    expressions: tuple[Mapping[str, Any], ...]
    node_counts: tuple[int, ...]
    library_fingerprint: str
    library_truncated: bool
    model_fingerprint: str

    def body(self) -> dict[str, Any]:
        return {
            "schema": "tempsynth.boolean-transition-model.v1",
            "dimension": self.dimension,
            "expressions": [dict(item) for item in self.expressions],
            "node_counts": list(self.node_counts),
            "library_fingerprint": self.library_fingerprint,
            "library_truncated": self.library_truncated,
            "epistemic_scope": "unique_within_bounded_boolean_grammar",
        }

    def __post_init__(self) -> None:
        if type(self.dimension) is not int or not 1 <= self.dimension <= 8:
            raise BooleanSynthesisError("model input dimension must be in [1, 8]")
        if not isinstance(self.expressions, (tuple, list)) or not self.expressions:
            raise BooleanSynthesisError("model requires at least one output expression")
        if not isinstance(self.node_counts, (tuple, list)) or len(self.node_counts) != len(self.expressions):
            raise BooleanSynthesisError("model expression and node-count dimensions disagree")
        if any(not isinstance(item, Mapping) for item in self.expressions):
            raise BooleanSynthesisError("model expressions must be AST objects")
        if any(type(count) is not int or count < 1 for count in self.node_counts):
            raise BooleanSynthesisError("model node counts must be positive integers")
        if type(self.library_truncated) is not bool:
            raise BooleanSynthesisError("library_truncated must be boolean")
        for field in ("library_fingerprint", "model_fingerprint"):
            value = getattr(self, field)
            if not isinstance(value, str) or len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
                raise BooleanSynthesisError(f"{field} must be lowercase SHA-256 hex")
        if value_digest(self.body()) != self.model_fingerprint:
            raise BooleanSynthesisError("model fingerprint does not match its canonical body")
        object.__setattr__(self, "expressions", tuple(dict(item) for item in self.expressions))
        object.__setattr__(self, "node_counts", tuple(self.node_counts))

    @property
    def input_dimension(self) -> int:
        """Return the number of input bits consumed by this Boolean model."""
        return self.dimension

    @property
    def output_dimension(self) -> int:
        """Return the number of output bits produced by this Boolean model."""
        return len(self.expressions)

    def to_dict(self) -> dict[str, Any]:
        return {**self.body(), "model_fingerprint": self.model_fingerprint}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "BooleanTransitionModel":
        """Restore a Boolean model only when its schema and fingerprint verify."""
        expected = {
            "schema", "dimension", "expressions", "node_counts",
            "library_fingerprint", "library_truncated", "epistemic_scope",
            "model_fingerprint",
        }
        if not isinstance(payload, Mapping) or set(payload) != expected:
            raise BooleanSynthesisError("Boolean model artifact fields do not match v1")
        if payload["schema"] != "tempsynth.boolean-transition-model.v1":
            raise BooleanSynthesisError("unsupported Boolean transition model schema")
        if payload["epistemic_scope"] != "unique_within_bounded_boolean_grammar":
            raise BooleanSynthesisError("Boolean model epistemic scope is unsupported")
        body = {key: payload[key] for key in expected if key != "model_fingerprint"}
        body = {key: value for key, value in body.items() if key != "epistemic_scope"}
        if value_digest(body) != payload["model_fingerprint"]:
            raise BooleanSynthesisError("Boolean model artifact fingerprint mismatch")
        return cls(
            dimension=payload["dimension"],
            expressions=tuple(payload["expressions"]),
            node_counts=tuple(payload["node_counts"]),
            library_fingerprint=payload["library_fingerprint"],
            library_truncated=payload["library_truncated"],
            model_fingerprint=payload["model_fingerprint"],
        )

    def predict(self, state: Sequence[int]) -> tuple[int, ...]:
        normalized = _state(state, self.dimension)
        return tuple(
            evaluate_boolean_expression(expression, normalized)
            for expression in self.expressions
        )


def _state_index(state: tuple[int, ...], dimension: int) -> int:
    index = 0
    for bit in state:
        index = (index << 1) | bit
    return index


def _normalize_observations(
    observations: Mapping[tuple[int, ...], tuple[int, ...]],
    dimension: int,
) -> dict[tuple[int, ...], tuple[int, ...]]:
    if not isinstance(observations, Mapping) or not observations:
        raise BooleanSynthesisError("observations must be a non-empty mapping")
    normalized = {}
    output_dimension = None
    for state, output in observations.items():
        key = _state(state, dimension)
        if not isinstance(output, (tuple, list)) or not output:
            raise BooleanSynthesisError("each observed output must be a non-empty bit vector")
        if output_dimension is None:
            output_dimension = len(output)
            if not 1 <= output_dimension <= 8:
                raise BooleanSynthesisError("output dimension must be in [1, 8]")
        if len(output) != output_dimension:
            raise BooleanSynthesisError("observed outputs must have one consistent dimension")
        value = tuple(_bit(item, "output bit") for item in output)
        if key in normalized:
            raise BooleanSynthesisError("duplicate observed state")
        normalized[key] = value
    return dict(sorted(normalized.items()))


def enumerate_boolean_expressions(
    dimension: int,
    *,
    max_nodes: int = 5,
    operators: Sequence[str] = _OPERATORS,
    max_expressions: int = 512,
) -> BooleanExpressionLibrary:
    """Enumerate unique Boolean functions by increasing AST node count."""
    if type(dimension) is not int or not 1 <= dimension <= 8:
        raise BooleanSynthesisError("dimension must be in [1, 8]")
    if type(max_nodes) is not int or not 1 <= max_nodes <= 12:
        raise BooleanSynthesisError("max_nodes must be in [1, 12]")
    if type(max_expressions) is not int or not 1 <= max_expressions <= 4096:
        raise BooleanSynthesisError("max_expressions must be in [1, 4096]")
    if not isinstance(operators, (tuple, list)) or not operators:
        raise BooleanSynthesisError("operators must be a non-empty sequence")
    normalized_operators = tuple(operators)
    if len(set(normalized_operators)) != len(normalized_operators):
        raise BooleanSynthesisError("operators must be unique")
    if any(item not in _OPERATORS for item in normalized_operators):
        raise BooleanSynthesisError("operator set contains an unsupported primitive")

    states = tuple(itertools.product((0, 1), repeat=dimension))
    by_cost: dict[int, list[BooleanExpression]] = {}
    by_signature: dict[tuple[int, ...], BooleanExpression] = {}

    def add(ast: dict[str, Any], table: tuple[int, ...], cost: int) -> None:
        if table in by_signature:
            return
        fingerprint = value_digest(ast)
        expression = BooleanExpression(ast, table, cost, fingerprint)
        by_signature[table] = expression
        by_cost.setdefault(cost, []).append(expression)

    for index in range(dimension):
        ast = {"op": "var", "index": index}
        add(ast, tuple(state[index] for state in states), 1)
    for value in (0, 1):
        add({"op": "const", "value": value}, (value,) * len(states), 1)

    truncated = False
    for cost in range(2, max_nodes + 1):
        generated = []
        if "not" in normalized_operators:
            for child in by_cost.get(cost - 1, ()):
                ast = {"op": "not", "arg": child.ast}
                table = tuple(1 - value for value in child.truth_table)
                generated.append((ast, table, cost))
        binary_ops = tuple(item for item in normalized_operators if item in _BINARY)
        for left_cost in range(1, cost - 1):
            right_cost = cost - 1 - left_cost
            if left_cost > right_cost:
                continue
            for left in by_cost.get(left_cost, ()):
                for right in by_cost.get(right_cost, ()):
                    if left_cost == right_cost and left.fingerprint > right.fingerprint:
                        continue
                    for op in binary_ops:
                        if op == "and":
                            table = tuple(a & b for a, b in zip(left.truth_table, right.truth_table))
                        elif op == "or":
                            table = tuple(a | b for a, b in zip(left.truth_table, right.truth_table))
                        else:
                            table = tuple(a ^ b for a, b in zip(left.truth_table, right.truth_table))
                        ast = {"op": op, "left": left.ast, "right": right.ast}
                        generated.append((ast, table, cost))
        for ast, table, node_count in generated:
            if table in by_signature:
                continue
            if len(by_signature) >= max_expressions:
                truncated = True
                break
            add(ast, table, node_count)
        if truncated:
            break

    expressions = tuple(sorted(
        by_signature.values(),
        key=lambda item: (item.node_count, item.fingerprint),
    ))
    body = {
        "schema": "tempsynth.boolean-expression-library.v1",
        "dimension": dimension,
        "max_nodes": max_nodes,
        "operators": list(normalized_operators),
        "truncated": truncated,
        "expressions": [
            {"ast": dict(item.ast), "node_count": item.node_count, "fingerprint": item.fingerprint}
            for item in expressions
        ],
    }
    return BooleanExpressionLibrary(
        dimension, max_nodes, normalized_operators,
        expressions, truncated, value_digest(body),
    )


class ActiveBooleanInterpreterSynthesizer:
    """Select discriminating external states until a bounded Boolean model is unique."""

    def __init__(self, library: BooleanExpressionLibrary):
        if not isinstance(library, BooleanExpressionLibrary):
            raise BooleanSynthesisError("library must be a BooleanExpressionLibrary")
        self.library = library
        self.states = tuple(itertools.product((0, 1), repeat=library.dimension))

    def select_next_query(
        self,
        observations: Mapping[tuple[int, ...], tuple[int, ...]],
        *,
        candidate_states: Sequence[Sequence[int]] | None = None,
    ) -> BooleanQuerySelection | None:
        normalized = _normalize_observations(observations, self.library.dimension)
        candidates = self.library.candidate_sets(normalized)
        if candidate_states is None:
            query_pool = self.states
        else:
            if not isinstance(candidate_states, (tuple, list)):
                raise BooleanSynthesisError("candidate_states must be a sequence")
            normalized_pool = tuple(_state(item, self.library.dimension) for item in candidate_states)
            if len(normalized_pool) != len(set(normalized_pool)):
                raise BooleanSynthesisError("candidate_states must be unique")
            query_pool = tuple(sorted(normalized_pool))
        best_state = None
        best_score = -1.0
        for state in query_pool:
            if state in normalized:
                continue
            score = 0.0
            for expressions in candidates:
                ones = sum(
                    item.truth_table[_state_index(state, self.library.dimension)]
                    for item in expressions
                )
                probability = ones / len(expressions)
                if 0.0 < probability < 1.0:
                    score -= (
                        probability * math.log2(probability)
                        + (1.0 - probability) * math.log2(1.0 - probability)
                    )
            if score > best_score:
                best_score = score
                best_state = state
        if best_state is None or best_score <= 0.0:
            return None
        return BooleanQuerySelection(
            best_state, best_score, tuple(len(item) for item in candidates),
        )

    def synthesize(
        self, observations: Mapping[tuple[int, ...], tuple[int, ...]],
    ) -> BooleanTransitionModel:
        normalized = _normalize_observations(observations, self.library.dimension)
        candidates = self.library.candidate_sets(normalized)
        counts = tuple(len(item) for item in candidates)
        if any(count != 1 for count in counts):
            raise AmbiguousModelError(f"observations leave candidate counts {counts}")
        expressions = tuple(item[0] for item in candidates)
        body = {
            "schema": "tempsynth.boolean-transition-model.v1",
            "dimension": self.library.dimension,
            "expressions": [dict(item.ast) for item in expressions],
            "node_counts": [item.node_count for item in expressions],
            "library_fingerprint": self.library.fingerprint,
            "library_truncated": self.library.truncated,
            "epistemic_scope": "unique_within_bounded_boolean_grammar",
        }
        return BooleanTransitionModel(
            self.library.dimension,
            tuple(dict(item.ast) for item in expressions),
            tuple(item.node_count for item in expressions),
            self.library.fingerprint,
            self.library.truncated,
            value_digest(body),
        )


__all__ = [
    "ActiveBooleanInterpreterSynthesizer", "AmbiguousModelError",
    "BooleanExpression", "BooleanExpressionLibrary", "BooleanQuerySelection",
    "BooleanSynthesisError", "BooleanTransitionModel", "NoConsistentModelError",
    "enumerate_boolean_expressions", "evaluate_boolean_expression",
]
