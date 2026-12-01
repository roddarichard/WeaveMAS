from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from typing import Dict, List, Optional, Set, Tuple

from structures import AgentNode, ExecutionPlan, HyperEdge


class AgentHyperGraph:
    def __init__(
        self,
        nodes: Iterable[AgentNode],
        edges: Iterable[HyperEdge],
        output_node_id: Optional[str] = None,
    ):
        node_list = list(nodes)
        edge_list = list(edges)

        self.nodes: Dict[str, AgentNode] = {
            node.node_id: node
            for node in node_list
        }

        self.edges: Dict[str, HyperEdge] = {
            edge.edge_id: edge
            for edge in edge_list
        }

        self.output_node_id = output_node_id

        if len(self.nodes) != len(node_list):
            raise ValueError("Duplicate node IDs are not allowed.")

        if len(self.edges) != len(edge_list):
            raise ValueError("Duplicate edge IDs are not allowed.")

        self._validate()

    def _validate(self) -> None:
        for edge in self.edges.values():
            for member in edge.members:
                if member not in self.nodes:
                    raise ValueError(
                        f"Hyperedge {edge.edge_id!r} contains "
                        f"unknown member {member!r}."
                    )

        if (
            self.output_node_id is not None
            and self.output_node_id not in self.nodes
        ):
            raise ValueError(
                f"Output node {self.output_node_id!r} "
                "does not exist."
            )

    def incident_edges(
        self,
        node_id: str,
    ) -> List[HyperEdge]:
        if node_id not in self.nodes:
            raise KeyError(f"Unknown node {node_id!r}.")

        return [
            edge
            for edge in self.edges.values()
            if node_id in edge.members
        ]

    def neighbors(
        self,
        node_id: str,
    ) -> Set[str]:
        neighbors: Set[str] = set()

        for edge in self.incident_edges(node_id):
            neighbors.update(edge.members)

        neighbors.discard(node_id)
        return neighbors

    def active_edges(
        self,
        plan: ExecutionPlan,
    ) -> Tuple[List[HyperEdge], Set[str]]:
        """
        A hyperedge remains active if:

        1. It was not explicitly pruned.
        2. At least two of its members remain active.
        """

        active: List[HyperEdge] = []
        skipped: Set[str] = set(plan.pruned_edges)

        for edge in self.edges.values():
            if edge.edge_id in plan.pruned_edges:
                continue

            active_members = [
                member
                for member in edge.members
                if member not in plan.pruned_nodes
            ]

            if len(active_members) < 2:
                skipped.add(edge.edge_id)
                continue

            active.append(edge)

        return active, skipped

    def topology_scores(self) -> Dict[str, float]:
        """
        Undirected hypergraph importance.

        Combines:

        1. Number of incident collaboration groups.
        2. Number of unique collaborating neighbors.
        """

        if not self.nodes:
            return {}

        number_of_nodes = len(self.nodes)
        number_of_edges = max(1, len(self.edges))

        scores: Dict[str, float] = {}

        for node_id in self.nodes:
            incident_degree = (
                len(self.incident_edges(node_id))
                / number_of_edges
            )

            if number_of_nodes <= 1:
                neighborhood_coverage = 1.0
            else:
                neighborhood_coverage = (
                    len(self.neighbors(node_id))
                    / (number_of_nodes - 1)
                )

            scores[node_id] = max(
                0.0,
                min(
                    1.0,
                    0.5 * incident_degree
                    + 0.5 * neighborhood_coverage,
                ),
            )

        return scores

    def incidence_matrix(
        self,
    ) -> Tuple[List[str], List[str], List[List[int]]]:
        """
        Returns the binary node-hyperedge incidence matrix.
        """

        node_ids = list(self.nodes)
        edge_ids = list(self.edges)

        matrix = [
            [
                int(node_id in self.edges[edge_id].members)
                for edge_id in edge_ids
            ]
            for node_id in node_ids
        ]

        return node_ids, edge_ids, matrix