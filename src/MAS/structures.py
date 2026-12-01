from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Set, Tuple


@dataclass
class ModelResponse:
    text: str
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None


AgentFunction = Callable[[str, Dict[str, str]], ModelResponse]


@dataclass
class AgentNode:
    node_id: str
    description: str
    expensive_model: AgentFunction
    cheap_model: AgentFunction
    # Optional model used for the unoptimized first-round evaluation.
    probe_model: Optional[AgentFunction] = None

    protected_from_pruning: bool = False

    # Relative cost per token. Replace with actual prices if desired.
    expensive_cost_weight: float = 1.0
    cheap_cost_weight: float = 0.15


@dataclass(frozen=True)
class HyperEdge:
    """
    An undirected multi-agent collaboration unit.

    Every active member contributes to and receives information from
    the same group. There is no source or target agent.
    """

    edge_id: str
    members: Tuple[str, ...]
    description: str = ""
    weight: float = 1.0

    def __post_init__(self) -> None:
        unique_members = tuple(dict.fromkeys(self.members))

        if len(unique_members) < 2:
            raise ValueError(
                f"Hyperedge {self.edge_id!r} must have at least "
                "two distinct members."
            )

        if self.weight <= 0:
            raise ValueError("Hyperedge weight must be positive.")

        object.__setattr__(self, "members", unique_members)


@dataclass
class ExecutionPlan:
    pruned_nodes: Set[str] = field(default_factory=set)
    pruned_edges: Set[str] = field(default_factory=set)
    quantized_nodes: Set[str] = field(default_factory=set)

    # Optional diagnostics produced by the learned policies.
    node_keep_probabilities: Dict[str, float] = field(
        default_factory=dict
    )
    edge_keep_probabilities: Dict[str, float] = field(
        default_factory=dict
    )
    quantization_probabilities: Dict[str, float] = field(
        default_factory=dict
    )
    node_relevance_scores: Dict[str, float] = field(
        default_factory=dict
    )
    edge_relevance_scores: Dict[str, float] = field(
        default_factory=dict
    )
    topology_scores: Dict[str, float] = field(
        default_factory=dict
    )

    # New output-redundancy diagnostics.
    redundancy_pair_similarities: Dict[str, float] = field(
        default_factory=dict
    )
    redundancy_pair_action_probabilities: Dict[
        str,
        Dict[str, float],
    ] = field(default_factory=dict)
    redundancy_pair_selected_actions: Dict[str, str] = field(
        default_factory=dict
    )


@dataclass
class NodeRoundExecution:
    round_index: int
    output: str
    input_tokens: int
    output_tokens: int
    raw_tokens: int
    weighted_cost: float


@dataclass
class NodeExecution:
    node_id: str
    model_tier: str
    output: str
    input_tokens: int
    output_tokens: int
    raw_tokens: int
    weighted_cost: float
    rounds: List[NodeRoundExecution]


@dataclass
class ExecutionResult:
    final_output: str
    node_executions: Dict[str, NodeExecution]
    skipped_nodes: Set[str]
    skipped_edges: Set[str]
    total_raw_tokens: int
    total_weighted_cost: float


@dataclass
class TrainingExample:
    task: str
    source: Optional[str] = None
    reference: Optional[str] = None
