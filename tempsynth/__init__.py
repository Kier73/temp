"""Transparent manual model construction."""

from .network import Layer, SparseLayer, ManualNetwork, NetworkError
from .sequence import ContextByteModel
from .artifact import ArtifactError, deserialize_network, serialize_network

__all__ = [
    "Layer", "SparseLayer", "ManualNetwork", "NetworkError", "ContextByteModel",
    "ArtifactError", "deserialize_network", "serialize_network",
]

from .relations import Atom, Rule, Derivation, RelationalModel, RelationModelError, InferenceLimitError

__all__ += ["Atom", "Rule", "Derivation", "RelationalModel", "RelationModelError", "InferenceLimitError"]

from .composition import (
    ComponentSpec, CompositionError, Connection, EvaluatorRegistry,
    ExecutionCheckpoint, ExecutionContext, ModelGraph, Port,
)
from .adapters import register_core_evaluators

__all__ += [
    "ComponentSpec", "CompositionError", "Connection", "EvaluatorRegistry",
    "ExecutionCheckpoint", "ExecutionContext", "ModelGraph", "Port", "register_core_evaluators",
]

from .structural import StructuralTokenError, observation_to_facts

__all__ += ["StructuralTokenError", "observation_to_facts"]

from .attention import select_attention_targets

__all__ += ["select_attention_targets"]

from .adaptive import AdaptiveTokenError, adaptive_token_to_facts, verify_adaptive_token

__all__ += ["AdaptiveTokenError", "adaptive_token_to_facts", "verify_adaptive_token"]

from .finite_observer import FiniteObserverError, minimize_future_observer

__all__ += ["FiniteObserverError", "minimize_future_observer"]

from .synthesis import (
    CandidateProposal, CandidateReport, CaseReceipt, ExperimentCase,
    SynthesisError, SynthesisLab, SynthesisPolicy, SynthesisRun,
)

__all__ += [
    "CandidateProposal", "CandidateReport", "CaseReceipt", "ExperimentCase",
    "SynthesisError", "SynthesisLab", "SynthesisPolicy", "SynthesisRun",
]

from .search import ConfigMutation, SearchError, enumerate_candidates

__all__ += ["ConfigMutation", "SearchError", "enumerate_candidates"]

from .ecpu_bridge import ECPUBridgeExportError, export_neural_graph

__all__ += ["ECPUBridgeExportError", "export_neural_graph"]

from .emulation_bridge import (
    EVALUATOR_ID as EMULATION_GENOME_EVALUATOR_ID,
    GENOME_SCHEMA as EMULATION_GENOME_SCHEMA,
    RESULT_SCHEMA as EMULATION_GENOME_RESULT_SCHEMA,
    EmulationGenomeBridgeError, emulation_genome_component,
    register_emulation_genome_evaluator,
)

__all__ += [
    "EMULATION_GENOME_EVALUATOR_ID", "EMULATION_GENOME_SCHEMA",
    "EMULATION_GENOME_RESULT_SCHEMA", "EmulationGenomeBridgeError",
    "emulation_genome_component", "register_emulation_genome_evaluator",
]

from .ecpu_checkpoint_bridge import (
    ECPUCheckpointBridgeError, export_execution_checkpoint,
    import_execution_checkpoint,
)

__all__ += [
    "ECPUCheckpointBridgeError", "export_execution_checkpoint",
    "import_execution_checkpoint",
]

from .evolution import (
    AddComponent, EvolutionError, ParetoFrontier, ParetoPoint,
    RemoveComponent, ResourceMeasurement, RewireConnection,
    apply_structural_mutations, build_pareto_frontier, dominates,
)

__all__ += [
    "AddComponent", "EvolutionError", "ParetoFrontier", "ParetoPoint",
    "RemoveComponent", "ResourceMeasurement", "RewireConnection",
    "apply_structural_mutations", "build_pareto_frontier", "dominates",
]

from .benchmark import InformationRetentionOracle, benchmark_candidate

__all__ += ["InformationRetentionOracle", "benchmark_candidate"]

from .datasets import (
    DatasetError, DatasetPartition, ExperimentDataset,
    PartitionedCandidateReport, PartitionedSynthesisLab, PartitionedSynthesisRun,
)

__all__ += [
    "DatasetError", "DatasetPartition", "ExperimentDataset",
    "PartitionedCandidateReport", "PartitionedSynthesisLab", "PartitionedSynthesisRun",
]

from .partial_observer import (
    PartialObserverError, common_enabled_actions,
    minimize_partial_future_observer, register_partial_observer_evaluator,
    partial_observer_witness_component, register_partial_observer_witness_evaluator,
    partial_observer_challenge_partition,
)

__all__ += [
    "PartialObserverError", "common_enabled_actions",
    "minimize_partial_future_observer", "register_partial_observer_evaluator",
    "partial_observer_witness_component", "register_partial_observer_witness_evaluator",
    "partial_observer_challenge_partition",
]

from .cegis import (
    CEGISError, CEGISRun, Counterexample, CounterexampleGuidedEvolution,
    EvolutionRound,
)

__all__ += [
    "CEGISError", "CEGISRun", "Counterexample",
    "CounterexampleGuidedEvolution", "EvolutionRound",
]

from .recipes import (
    DeterministicMutationPlanner, FailureSignature, MutationRecipe, RecipeError,
)

__all__ += [
    "DeterministicMutationPlanner", "FailureSignature", "MutationRecipe", "RecipeError",
]

from .evolution_adapters import (
    EvolutionAdapterError, ObserverChallengeSource, RecipeProposalSource,
)

__all__ += [
    "EvolutionAdapterError", "ObserverChallengeSource", "RecipeProposalSource",
]

from .structural_vision_bridge import (
    StructuralVisionBridgeError, StructuralVisionGroundEnvelope,
    structural_vision_challenge_partition, structural_vision_finite_ground,
)

__all__ += [
    "StructuralVisionBridgeError", "StructuralVisionGroundEnvelope",
    "structural_vision_challenge_partition", "structural_vision_finite_ground",
]

from .q16 import (
    Q16_HALF, Q16_NETWORK_SCHEMA, Q16_SCALE, SUPPORTED_Q16_ACTIVATIONS,
    Q16Error, Q16Layer, Q16Network, Q16SparseLayer,
    assert_zero_float_json, canonical_zero_float_json, domain_digest_zero_float,
    q16_activate, q16_add_sat, q16_from_rational, q16_mac_tie_even,
    q16_mul_ceil_nat, q16_mul_tie_even, q16_network_from_manifest, q16_sub_sat,
    register_q16_evaluators,
)
from .lowering import (
    LoweringError, VDNALoweringArtifact, VDNATileSpec, VDNATiledLoweringArtifact,
    execute_tiled_vdna_artifact,
    lower_q16_to_procedural_genome_cert, lower_q16_to_vdna, lower_q16_to_vdna_tiled,
    lower_q16_to_vlkc_affine_z32_spec, quantize_manual_network_to_q16,
)
from .rtl_lowering import (
    RTL_LOWERING_SCHEMA, Q16VerilogArtifact,
    audit_verilog_zero_float, emit_q16_verilog_testbench, lower_q16_to_verilog,
)

__all__ += [
    "Q16_HALF", "Q16_NETWORK_SCHEMA", "Q16_SCALE", "SUPPORTED_Q16_ACTIVATIONS",
    "Q16Error", "Q16Layer", "Q16Network", "Q16SparseLayer",
    "assert_zero_float_json", "canonical_zero_float_json", "domain_digest_zero_float",
    "q16_activate", "q16_add_sat", "q16_from_rational", "q16_mac_tie_even",
    "q16_mul_ceil_nat", "q16_mul_tie_even", "q16_network_from_manifest", "q16_sub_sat",
    "register_q16_evaluators",
    "LoweringError", "VDNALoweringArtifact", "VDNATileSpec", "VDNATiledLoweringArtifact",
    "execute_tiled_vdna_artifact",
    "lower_q16_to_procedural_genome_cert", "lower_q16_to_vdna", "lower_q16_to_vdna_tiled",
    "lower_q16_to_vlkc_affine_z32_spec", "quantize_manual_network_to_q16",
    "RTL_LOWERING_SCHEMA", "Q16VerilogArtifact",
    "audit_verilog_zero_float", "emit_q16_verilog_testbench", "lower_q16_to_verilog",
]

from .external import (
    ExternalIOError, Interpretation, InterpreterReceipt,
    InterpreterRegistry, InterpreterSpec, SourceAddress, SourceRef, SourceSnapshot, WriteCapability, WriteReceipt,
    interpret, register_core_interpreters, snapshot_from_range_observation,
    source_address_from_descriptor, write_external,
)

__all__ += [
    "ExternalIOError", "Interpretation", "InterpreterReceipt",
    "InterpreterRegistry", "InterpreterSpec", "SourceAddress", "SourceRef", "SourceSnapshot",
    "WriteCapability", "WriteReceipt", "interpret", "register_core_interpreters", "snapshot_from_range_observation",
    "source_address_from_descriptor", "write_external",
]

from .epistemics import (
    EpistemicError, EvidenceLink, StructuralClaim, VerificationReceipt,
    adjudicate_claim,
)

__all__ += [
    "EpistemicError", "EvidenceLink", "StructuralClaim",
    "VerificationReceipt", "adjudicate_claim",
]

from .planning import (
    InterpreterPlanningError, InterpreterPlan, InterpreterPlanSearch,
    execute_interpreter_plan, search_interpreter_plans,
)

__all__ += [
    "InterpreterPlanningError", "InterpreterPlan", "InterpreterPlanSearch",
    "execute_interpreter_plan", "search_interpreter_plans",
]

from .acquisition import (
    AcquisitionBudget, AcquisitionError, AcquisitionPlan, AcquisitionQuery,
    AcquisitionReceipt, apply_acquisition_observation,
    acquisition_queries_from_structural_observation, select_next_acquisition,
    structural_observation_fingerprint,
)

__all__ += [
    "AcquisitionBudget", "AcquisitionError", "AcquisitionPlan", "AcquisitionQuery",
    "AcquisitionReceipt", "apply_acquisition_observation", "select_next_acquisition",
    "acquisition_queries_from_structural_observation", "structural_observation_fingerprint",
]

from .structural_acquisition_bridge import (
    StructuralAcquisitionError, StructuralRangeExecution, StructuralRangePlan,
    StructuralRangeReceipt, StructuralRangeRequest, build_structural_range_plan,
    execute_structural_range_plan,
)

__all__ += [
    "StructuralAcquisitionError", "StructuralRangeExecution", "StructuralRangePlan",
    "StructuralRangeReceipt", "StructuralRangeRequest", "build_structural_range_plan",
    "execute_structural_range_plan",
]

from .writes import DurableWriteError, write_external_durable

__all__ += ["DurableWriteError", "write_external_durable"]

from .boolean_synthesis import (
    ActiveBooleanInterpreterSynthesizer, AmbiguousModelError,
    BooleanExpression, BooleanExpressionLibrary, BooleanQuerySelection,
    BooleanSynthesisError, BooleanTransitionModel, NoConsistentModelError,
    enumerate_boolean_expressions, evaluate_boolean_expression,
)

__all__ += [
    "ActiveBooleanInterpreterSynthesizer", "AmbiguousModelError",
    "BooleanExpression", "BooleanExpressionLibrary", "BooleanQuerySelection",
    "BooleanSynthesisError", "BooleanTransitionModel", "NoConsistentModelError",
    "enumerate_boolean_expressions", "evaluate_boolean_expression",
]


from .boolean_source import (
    BooleanSourceError, BooleanTransitionSource,
    synthesize_boolean_source, synthesize_boolean_source_adaptive,
)

__all__ += [
    "BooleanSourceError", "BooleanTransitionSource",
    "synthesize_boolean_source", "synthesize_boolean_source_adaptive",
]

from .anf_synthesis import (
    ANFSynthesisError, GF2IncrementalANFSolver, NoConsistentANFModelError,
    SCHEMA_V2 as BOOLEAN_ANF_SCHEMA_V2, TBOOL2TransitionSource,
    anf_terms_to_ast, encode_tbool2, monomial_basis,
    synthesize_boolean_anf_source_adaptive,
)

__all__ += [
    "ANFSynthesisError", "GF2IncrementalANFSolver", "NoConsistentANFModelError",
    "BOOLEAN_ANF_SCHEMA_V2", "TBOOL2TransitionSource",
    "anf_terms_to_ast", "encode_tbool2", "monomial_basis",
    "synthesize_boolean_anf_source_adaptive",
]

from .handwrite_ai import (
    ActiveLStarQuotientLearner, BlackBoxStatefulWorld, HANDWRITTEN_AI_SCHEMA,
    HandwriteAIError, HandwrittenQ16Automaton, OUTCOME_ACCEPTED,
    OUTCOME_REFUSED_CONFLICT, OUTCOME_REFUSED_NEITHER, OUTCOME_REFUSED_REFUTED,
    QuotientAutomaton, handwrite_q16_automaton_network,
    run_drift_self_improvement_cycle,
)

__all__ += [
    "ActiveLStarQuotientLearner", "BlackBoxStatefulWorld", "HANDWRITTEN_AI_SCHEMA",
    "HandwriteAIError", "HandwrittenQ16Automaton", "OUTCOME_ACCEPTED",
    "OUTCOME_REFUSED_CONFLICT", "OUTCOME_REFUSED_NEITHER", "OUTCOME_REFUSED_REFUTED",
    "QuotientAutomaton", "handwrite_q16_automaton_network",
    "run_drift_self_improvement_cycle",
]

from .q16_neural_rup import (
    HardenedUniversalQ16Transformer,
    Q16_NEURAL_RUP_SCHEMA,
    Q16NeuralRUPCompilation,
    Q16NeuralRUPVerifier,
    UNIVERSAL_Q16_DRAT_SCHEMA,
    apply_q16_linear_row_major,
    build_orthogonal_direct_sum_projection,
    compile_cnf_to_q16_rup_network,
    idx_to_lit,
    lit_to_idx,
    normalize_clause,
    parse_prompt_cnf_drat,
    q16_binary_attn_kronecker,
    q16_bipolar_dot,
    q16_clamp_unit_int,
    q16_heaviside_int,
    q16_matmul_pure,
    verify_orthogonal_graft_zero_lsb,
    verify_prompt_encoded_drat,
)

__all__ += [
    "HardenedUniversalQ16Transformer",
    "Q16_NEURAL_RUP_SCHEMA",
    "Q16NeuralRUPCompilation",
    "Q16NeuralRUPVerifier",
    "UNIVERSAL_Q16_DRAT_SCHEMA",
    "apply_q16_linear_row_major",
    "build_orthogonal_direct_sum_projection",
    "compile_cnf_to_q16_rup_network",
    "idx_to_lit",
    "lit_to_idx",
    "normalize_clause",
    "parse_prompt_cnf_drat",
    "q16_binary_attn_kronecker",
    "q16_bipolar_dot",
    "q16_clamp_unit_int",
    "q16_heaviside_int",
    "q16_matmul_pure",
    "verify_orthogonal_graft_zero_lsb",
    "verify_prompt_encoded_drat",
]
