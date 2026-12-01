from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn
from torch.distributions import Bernoulli, Categorical

from embeddings import EmbeddingProvider, cosine_similarity
from hypergraph import AgentHyperGraph
from structures import (
    ExecutionPlan,
    NodeExecution,
)


KEEP_BOTH = 0
REMOVE_LEFT = 1
REMOVE_RIGHT = 2

ACTION_NAMES = {
    KEEP_BOTH: "keep_both",
    REMOVE_LEFT: "remove_left",
    REMOVE_RIGHT: "remove_right",
}


@dataclass(frozen=True)
class RedundancyPair:
    left_node_id: str
    right_node_id: str
    similarity: float

    @property
    def key(self) -> str:
        return (
            f"{self.left_node_id}::{self.right_node_id}"
        )


@dataclass
class PolicySample:
    plan: ExecutionPlan
    log_probability: torch.Tensor
    entropy: torch.Tensor


class FeatureBuilder:
    """
    Builds features from actual agent outputs.

    Role and edge descriptions are not embedded. Node identity is
    represented with a one-hot feature, while semantic information
    comes exclusively from the output produced during the probe.
    """

    def __init__(
        self,
        graph: AgentHyperGraph,
        embedding_provider: EmbeddingProvider,
        similarity_threshold: float = 0.90,
        device: Optional[torch.device] = None,
    ):
        if not 0.0 <= similarity_threshold <= 1.0:
            raise ValueError(
                "similarity_threshold must be in [0, 1]."
            )

        self.graph = graph
        self.embedding_provider = embedding_provider
        self.similarity_threshold = similarity_threshold
        self.device = device or torch.device("cpu")

        self.node_ids = list(graph.nodes)
        self.edge_ids = list(graph.edges)

        self.node_index = {
            node_id: index
            for index, node_id in enumerate(self.node_ids)
        }

        sample_embedding = embedding_provider.embed("")
        self.embedding_dimension = len(sample_embedding)

        # Output embedding + node identity + seven scalar features.
        self.node_feature_dimension = (
            self.embedding_dimension
            + len(self.node_ids)
            + 7
        )

        self.topology_scores = graph.topology_scores()
        self._output_embedding_cache: Dict[
            str,
            List[float],
        ] = {}

        _, _, incidence = graph.incidence_matrix()

        self.base_incidence = torch.tensor(
            incidence,
            dtype=torch.float32,
            device=self.device,
        )

    def output_embedding(self, output: str) -> List[float]:
        if output not in self._output_embedding_cache:
            self._output_embedding_cache[output] = (
                self.embedding_provider.embed(output)
            )

        return self._output_embedding_cache[output]

    def output_embeddings(
        self,
        agent_outputs: Dict[str, str],
    ) -> Dict[str, List[float]]:
        return {
            node_id: self.output_embedding(
                agent_outputs.get(node_id, "")
            )
            for node_id in self.node_ids
        }

    def redundancy_pairs(
        self,
        agent_outputs: Dict[str, str],
    ) -> List[RedundancyPair]:
        embeddings = self.output_embeddings(agent_outputs)
        pairs: List[RedundancyPair] = []

        available_node_ids = [
            node_id
            for node_id in self.node_ids
            if agent_outputs.get(node_id, "").strip()
        ]

        for left_node_id, right_node_id in combinations(
            available_node_ids,
            2,
        ):
            left_node = self.graph.nodes[left_node_id]
            right_node = self.graph.nodes[right_node_id]

            # There is no valid pruning action when both nodes are
            # protected.
            if (
                left_node.protected_from_pruning
                and right_node.protected_from_pruning
            ):
                continue

            similarity = cosine_similarity(
                embeddings[left_node_id],
                embeddings[right_node_id],
            )

            if similarity < self.similarity_threshold:
                continue

            pairs.append(
                RedundancyPair(
                    left_node_id=left_node_id,
                    right_node_id=right_node_id,
                    similarity=similarity,
                )
            )

        pairs.sort(
            key=lambda pair: pair.similarity,
            reverse=True,
        )

        return pairs

    def node_features(
        self,
        agent_outputs: Dict[str, str],
        node_executions: Optional[
            Dict[str, NodeExecution]
        ] = None,
    ) -> torch.Tensor:
        node_executions = node_executions or {}
        embeddings = self.output_embeddings(agent_outputs)

        maximum_output_tokens = max(
            (
                execution.output_tokens
                for execution in node_executions.values()
            ),
            default=1,
        )

        maximum_weighted_cost = max(
            (
                execution.weighted_cost
                for execution in node_executions.values()
            ),
            default=1.0,
        )

        maximum_output_tokens = max(
            1,
            maximum_output_tokens,
        )
        maximum_weighted_cost = max(
            1e-8,
            maximum_weighted_cost,
        )

        features: List[List[float]] = []

        for node_id in self.node_ids:
            node = self.graph.nodes[node_id]
            output = agent_outputs.get(node_id, "")
            execution = node_executions.get(node_id)

            identity = [0.0] * len(self.node_ids)
            identity[self.node_index[node_id]] = 1.0

            incident_ratio = (
                len(self.graph.incident_edges(node_id))
                / max(1, len(self.graph.edges))
            )

            if len(self.graph.nodes) <= 1:
                neighbor_ratio = 1.0
            else:
                neighbor_ratio = (
                    len(self.graph.neighbors(node_id))
                    / (len(self.graph.nodes) - 1)
                )

            output_token_ratio = (
                execution.output_tokens
                / maximum_output_tokens
                if execution is not None
                else 0.0
            )

            weighted_cost_ratio = (
                execution.weighted_cost
                / maximum_weighted_cost
                if execution is not None
                else 0.0
            )

            cheap_cost_ratio = (
                node.cheap_cost_weight
                / max(node.expensive_cost_weight, 1e-8)
            )

            scalar_features = [
                float(bool(output.strip())),
                output_token_ratio,
                weighted_cost_ratio,
                incident_ratio,
                neighbor_ratio,
                float(node.protected_from_pruning),
                cheap_cost_ratio,
            ]

            features.append(
                embeddings[node_id]
                + identity
                + scalar_features
            )

        return torch.tensor(
            features,
            dtype=torch.float32,
            device=self.device,
        )

    def incidence_tensor(
        self,
        redundancy_pairs: Sequence[
            RedundancyPair
        ] = (),
    ) -> torch.Tensor:
        """
        Return node-to-hyperedge incidence.

        Original collaboration groups are retained. Each output-similar
        pair is added as a two-node hyperedge so that similarity also
        participates in GNN message passing.
        """

        if not redundancy_pairs:
            return self.base_incidence

        similarity_incidence = torch.zeros(
            (
                len(self.node_ids),
                len(redundancy_pairs),
            ),
            dtype=torch.float32,
            device=self.device,
        )

        for pair_index, pair in enumerate(
            redundancy_pairs
        ):
            similarity_incidence[
                self.node_index[pair.left_node_id],
                pair_index,
            ] = pair.similarity
            similarity_incidence[
                self.node_index[pair.right_node_id],
                pair_index,
            ] = pair.similarity

        return torch.cat(
            [
                self.base_incidence,
                similarity_incidence,
            ],
            dim=1,
        )


class HypergraphConvolution(nn.Module):
    """
    Native PyTorch node -> hyperedge -> node message passing.
    """

    def __init__(
        self,
        hidden_dimension: int,
        dropout: float = 0.10,
    ):
        super().__init__()

        self.self_projection = nn.Linear(
            hidden_dimension,
            hidden_dimension,
        )
        self.message_projection = nn.Linear(
            hidden_dimension,
            hidden_dimension,
        )
        self.normalization = nn.LayerNorm(
            hidden_dimension
        )
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()

    def forward(
        self,
        node_states: torch.Tensor,
        incidence: torch.Tensor,
    ) -> torch.Tensor:
        if incidence.shape[1] == 0:
            neighbor_messages = torch.zeros_like(
                node_states
            )
        else:
            edge_degrees = (
                incidence.sum(dim=0, keepdim=False)
                .clamp_min(1e-8)
                .unsqueeze(-1)
            )

            edge_states = (
                incidence.transpose(0, 1) @ node_states
            ) / edge_degrees

            node_degrees = (
                incidence.sum(dim=1, keepdim=False)
                .clamp_min(1e-8)
                .unsqueeze(-1)
            )

            neighbor_messages = (
                incidence @ edge_states
            ) / node_degrees

        update = (
            self.self_projection(node_states)
            + self.message_projection(neighbor_messages)
        )

        update = self.activation(update)
        update = self.dropout(update)

        return self.normalization(
            node_states + update
        )


class HypergraphEncoder(nn.Module):
    def __init__(
        self,
        input_dimension: int,
        hidden_dimension: int,
        layers: int = 2,
        dropout: float = 0.10,
    ):
        super().__init__()

        if layers < 1:
            raise ValueError(
                "A GNN must have at least one layer."
            )

        self.input_projection = nn.Sequential(
            nn.Linear(
                input_dimension,
                hidden_dimension,
            ),
            nn.LayerNorm(hidden_dimension),
            nn.GELU(),
        )

        self.layers = nn.ModuleList(
            [
                HypergraphConvolution(
                    hidden_dimension=hidden_dimension,
                    dropout=dropout,
                )
                for _ in range(layers)
            ]
        )

    def forward(
        self,
        node_features: torch.Tensor,
        incidence: torch.Tensor,
    ) -> torch.Tensor:
        node_states = self.input_projection(
            node_features
        )

        for layer in self.layers:
            node_states = layer(
                node_states,
                incidence,
            )

        return node_states


class AgentPrunePolicy(nn.Module):
    """
    For every output-similar pair, predicts one of:

        0. Keep both nodes.
        1. Remove the left node.
        2. Remove the right node.

    Candidate pairs come only from similarity between actual probe
    outputs. A hypergraph GNN supplies topology-aware node states.
    """

    def __init__(
        self,
        graph: AgentHyperGraph,
        features: FeatureBuilder,
        hidden_dimension: int = 128,
        gnn_layers: int = 2,
        dropout: float = 0.10,
    ):
        super().__init__()

        self.graph = graph
        self.features = features

        self.encoder = HypergraphEncoder(
            input_dimension=(
                features.node_feature_dimension
            ),
            hidden_dimension=hidden_dimension,
            layers=gnn_layers,
            dropout=dropout,
        )

        pair_dimension = (
            4 * hidden_dimension + 1
        )

        self.pair_network = nn.Sequential(
            nn.Linear(
                pair_dimension,
                hidden_dimension,
            ),
            nn.LayerNorm(hidden_dimension),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dimension, 3),
        )

        self.to(features.device)

    def _pair_logits(
        self,
        node_states: torch.Tensor,
        pairs: Sequence[RedundancyPair],
    ) -> torch.Tensor:
        if not pairs:
            return torch.empty(
                (0, 3),
                dtype=node_states.dtype,
                device=node_states.device,
            )

        left_indices = torch.tensor(
            [
                self.features.node_index[
                    pair.left_node_id
                ]
                for pair in pairs
            ],
            dtype=torch.long,
            device=node_states.device,
        )

        right_indices = torch.tensor(
            [
                self.features.node_index[
                    pair.right_node_id
                ]
                for pair in pairs
            ],
            dtype=torch.long,
            device=node_states.device,
        )

        left_states = node_states[left_indices]
        right_states = node_states[right_indices]

        similarities = torch.tensor(
            [pair.similarity for pair in pairs],
            dtype=node_states.dtype,
            device=node_states.device,
        ).unsqueeze(-1)

        pair_features = torch.cat(
            [
                left_states,
                right_states,
                torch.abs(
                    left_states - right_states
                ),
                left_states * right_states,
                similarities,
            ],
            dim=-1,
        )

        return self.pair_network(pair_features)

    def sample_plan(
        self,
        agent_outputs: Dict[str, str],
        node_executions: Optional[
            Dict[str, NodeExecution]
        ] = None,
        deterministic: bool = False,
    ) -> PolicySample:
        pairs = self.features.redundancy_pairs(
            agent_outputs
        )

        node_features = self.features.node_features(
            agent_outputs=agent_outputs,
            node_executions=node_executions,
        )

        incidence = self.features.incidence_tensor(
            pairs
        )

        node_states = self.encoder(
            node_features,
            incidence,
        )

        pair_logits = self._pair_logits(
            node_states,
            pairs,
        )

        pruned_nodes = set()
        log_probabilities: List[torch.Tensor] = []
        entropies: List[torch.Tensor] = []

        node_keep_probabilities = {
            node_id: 1.0
            for node_id in self.features.node_ids
        }

        pair_similarities = {
            pair.key: pair.similarity
            for pair in pairs
        }

        pair_probability_map: Dict[
            str,
            Dict[str, float],
        ] = {}

        pair_action_map: Dict[str, str] = {}

        for pair_index, pair in enumerate(pairs):
            # Once either member has been removed, this overlapping
            # pair no longer represents a valid two-node decision.
            if (
                pair.left_node_id in pruned_nodes
                or pair.right_node_id in pruned_nodes
            ):
                pair_action_map[pair.key] = (
                    "skipped_overlap"
                )
                continue

            masked_logits = pair_logits[
                pair_index
            ].clone()

            left_node = self.graph.nodes[
                pair.left_node_id
            ]
            right_node = self.graph.nodes[
                pair.right_node_id
            ]

            if left_node.protected_from_pruning:
                masked_logits[REMOVE_LEFT] = (
                    torch.finfo(
                        masked_logits.dtype
                    ).min
                )

            if right_node.protected_from_pruning:
                masked_logits[REMOVE_RIGHT] = (
                    torch.finfo(
                        masked_logits.dtype
                    ).min
                )

            distribution = Categorical(
                logits=masked_logits
            )

            if deterministic:
                action = torch.argmax(
                    masked_logits
                )
            else:
                action = distribution.sample()

            probabilities = distribution.probs

            log_probabilities.append(
                distribution.log_prob(action)
            )
            entropies.append(
                distribution.entropy()
            )

            pair_probability_map[pair.key] = {
                ACTION_NAMES[action_index]: float(
                    probabilities[action_index]
                    .detach()
                    .cpu()
                )
                for action_index in range(3)
            }

            selected_action = int(action.item())
            pair_action_map[pair.key] = (
                ACTION_NAMES[selected_action]
            )

            node_keep_probabilities[
                pair.left_node_id
            ] = min(
                node_keep_probabilities[
                    pair.left_node_id
                ],
                float(
                    (
                        1.0
                        - probabilities[REMOVE_LEFT]
                    )
                    .detach()
                    .cpu()
                ),
            )

            node_keep_probabilities[
                pair.right_node_id
            ] = min(
                node_keep_probabilities[
                    pair.right_node_id
                ],
                float(
                    (
                        1.0
                        - probabilities[REMOVE_RIGHT]
                    )
                    .detach()
                    .cpu()
                ),
            )

            if selected_action == REMOVE_LEFT:
                pruned_nodes.add(
                    pair.left_node_id
                )
            elif selected_action == REMOVE_RIGHT:
                pruned_nodes.add(
                    pair.right_node_id
                )

        for node_id in pruned_nodes:
            node_keep_probabilities[node_id] = 0.0

        # Hyperedges are not independently pruned. They are only
        # deactivated when node pruning leaves fewer than two members.
        pruned_edges = {
            edge_id
            for edge_id, edge in self.graph.edges.items()
            if sum(
                member not in pruned_nodes
                for member in edge.members
            ) < 2
        }

        edge_keep_probabilities = {
            edge_id: (
                0.0
                if edge_id in pruned_edges
                else 1.0
            )
            for edge_id in self.features.edge_ids
        }

        zero = torch.zeros(
            (),
            device=self.features.device,
        )

        total_log_probability = (
            torch.stack(log_probabilities).sum()
            if log_probabilities
            else zero
        )

        mean_entropy = (
            torch.stack(entropies).mean()
            if entropies
            else zero
        )

        return PolicySample(
            plan=ExecutionPlan(
                pruned_nodes=pruned_nodes,
                pruned_edges=pruned_edges,
                node_keep_probabilities=(
                    node_keep_probabilities
                ),
                edge_keep_probabilities=(
                    edge_keep_probabilities
                ),
                topology_scores=dict(
                    self.features.topology_scores
                ),
                redundancy_pair_similarities=(
                    pair_similarities
                ),
                redundancy_pair_action_probabilities=(
                    pair_probability_map
                ),
                redundancy_pair_selected_actions=(
                    pair_action_map
                ),
            ),
            log_probability=total_log_probability,
            entropy=mean_entropy,
        )


class AgentQuantPolicy(nn.Module):
    """
    Learns P(use cheap model | probe outputs, hypergraph).

    Quantization also uses the GNN, rather than independently scoring
    node feature vectors.
    """

    def __init__(
        self,
        graph: AgentHyperGraph,
        features: FeatureBuilder,
        hidden_dimension: int = 128,
        gnn_layers: int = 2,
        dropout: float = 0.10,
    ):
        super().__init__()

        self.graph = graph
        self.features = features

        self.encoder = HypergraphEncoder(
            input_dimension=(
                features.node_feature_dimension
            ),
            hidden_dimension=hidden_dimension,
            layers=gnn_layers,
            dropout=dropout,
        )

        self.output_network = nn.Linear(
            hidden_dimension,
            1,
        )

        self.to(features.device)

    def sample_plan(
        self,
        agent_outputs: Dict[str, str],
        base_plan: ExecutionPlan,
        node_executions: Optional[
            Dict[str, NodeExecution]
        ] = None,
        deterministic: bool = False,
    ) -> PolicySample:
        pairs = self.features.redundancy_pairs(
            agent_outputs
        )

        node_features = self.features.node_features(
            agent_outputs=agent_outputs,
            node_executions=node_executions,
        )

        incidence = self.features.incidence_tensor(
            pairs
        )

        node_states = self.encoder(
            node_features,
            incidence,
        )

        cheap_logits = self.output_network(
            node_states
        ).squeeze(-1)

        cheap_probabilities = torch.sigmoid(
            cheap_logits
        )

        quantized_nodes = set()
        probability_map: Dict[str, float] = {}

        log_probabilities: List[torch.Tensor] = []
        entropies: List[torch.Tensor] = []

        for index, node_id in enumerate(
            self.features.node_ids
        ):
            if node_id in base_plan.pruned_nodes:
                continue

            distribution = Bernoulli(
                logits=cheap_logits[index]
            )

            if deterministic:
                use_cheap_model = (
                    cheap_logits[index] >= 0
                ).float()
            else:
                use_cheap_model = (
                    distribution.sample()
                )

            log_probabilities.append(
                distribution.log_prob(
                    use_cheap_model
                )
            )
            entropies.append(
                distribution.entropy()
            )

            probability_map[node_id] = float(
                cheap_probabilities[index]
                .detach()
                .cpu()
            )

            if use_cheap_model.item() >= 0.5:
                quantized_nodes.add(node_id)

        zero = torch.zeros(
            (),
            device=self.features.device,
        )

        total_log_probability = (
            torch.stack(log_probabilities).sum()
            if log_probabilities
            else zero
        )

        mean_entropy = (
            torch.stack(entropies).mean()
            if entropies
            else zero
        )

        plan = ExecutionPlan(
            pruned_nodes=set(
                base_plan.pruned_nodes
            ),
            pruned_edges=set(
                base_plan.pruned_edges
            ),
            quantized_nodes=quantized_nodes,
            node_keep_probabilities=dict(
                base_plan.node_keep_probabilities
            ),
            edge_keep_probabilities=dict(
                base_plan.edge_keep_probabilities
            ),
            quantization_probabilities=(
                probability_map
            ),
            node_relevance_scores=dict(
                base_plan.node_relevance_scores
            ),
            edge_relevance_scores=dict(
                base_plan.edge_relevance_scores
            ),
            topology_scores=dict(
                base_plan.topology_scores
            ),
            redundancy_pair_similarities=dict(
                base_plan.redundancy_pair_similarities
            ),
            redundancy_pair_action_probabilities={
                pair_key: dict(probabilities)
                for pair_key, probabilities
                in (
                    base_plan
                    .redundancy_pair_action_probabilities
                    .items()
                )
            },
            redundancy_pair_selected_actions=dict(
                base_plan
                .redundancy_pair_selected_actions
            ),
        )

        return PolicySample(
            plan=plan,
            log_probability=total_log_probability,
            entropy=mean_entropy,
        )
