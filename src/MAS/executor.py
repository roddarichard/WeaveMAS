from __future__ import annotations

import re
from typing import Dict, List, Optional, Set

from hypergraph import AgentHyperGraph
from structures import (
    ExecutionPlan,
    ExecutionResult,
    NodeExecution,
    NodeRoundExecution,
)


def estimate_tokens(text: str) -> int:
    if not text:
        return 0

    tokens = re.findall(r"\w+|[^\w\s]", text)
    return max(1, int(len(tokens) * 1.25))


class AgentExecutor:
    def __init__(
        self,
        graph: AgentHyperGraph,
        rounds: int = 3,
        include_self_history: bool = True,
    ):
        if rounds < 1:
            raise ValueError("rounds must be at least one.")

        self.graph = graph
        self.rounds = rounds
        self.include_self_history = include_self_history

    def probe(self, task: str) -> ExecutionResult:
        """
        Run one unpruned, expensive-model round.

        These outputs are used to detect redundant agent pairs. The
        cost of this round is retained when execution continues.
        """
        result = self._execute_range(
            task=task,
            plan=ExecutionPlan(),
            start_round=0,
            end_round=1,
            previous_outputs={},
            round_records={},
            tier_sets={},
        )

        return result

    def continue_from_probe(
        self,
        task: str,
        probe_result: ExecutionResult,
        plan: Optional[ExecutionPlan] = None,
    ) -> ExecutionResult:
        """
        Continue execution after the one-round probe.

        Nodes selected for pruning do not participate in later rounds.
        Their probe cost remains part of the final execution cost.
        """

        plan = plan or ExecutionPlan()

        for execution in probe_result.node_executions.values():
            if len(execution.rounds) != 1:
                raise ValueError(
                    "continue_from_probe requires a result created "
                    "by AgentExecutor.probe()."
                )

        round_records = {
            node_id: list(execution.rounds)
            for node_id, execution
            in probe_result.node_executions.items()
        }

        tier_sets: Dict[str, Set[str]] = {
            node_id: {execution.model_tier}
            for node_id, execution
            in probe_result.node_executions.items()
        }

        # A pruned node's probe output is not supplied to subsequent
        # rounds.
        previous_outputs = {
            node_id: execution.output
            for node_id, execution
            in probe_result.node_executions.items()
            if node_id not in plan.pruned_nodes
        }

        if self.rounds == 1:
            active_edges, skipped_edges = (
                self.graph.active_edges(plan)
            )
            del active_edges

            return self._build_result(
                plan=plan,
                previous_outputs=previous_outputs,
                round_records=round_records,
                tier_sets=tier_sets,
                skipped_edges=skipped_edges,
            )

        return self._execute_range(
            task=task,
            plan=plan,
            start_round=1,
            end_round=self.rounds,
            previous_outputs=previous_outputs,
            round_records=round_records,
            tier_sets=tier_sets,
        )

    def execute(
        self,
        task: str,
        plan: Optional[ExecutionPlan] = None,
    ) -> ExecutionResult:
        """
        Execute a plan from the first round.

        This method is retained for callers that do not require
        output-based pruning.
        """

        return self._execute_range(
            task=task,
            plan=plan or ExecutionPlan(),
            start_round=0,
            end_round=self.rounds,
            previous_outputs={},
            round_records={},
            tier_sets={},
        )

    def _execute_range(
        self,
        task: str,
        plan: ExecutionPlan,
        start_round: int,
        end_round: int,
        previous_outputs: Dict[str, str],
        round_records: Dict[
            str,
            List[NodeRoundExecution],
        ],
        tier_sets: Dict[str, Set[str]],
    ) -> ExecutionResult:
        active_node_ids = [
            node_id
            for node_id in self.graph.nodes
            if node_id not in plan.pruned_nodes
        ]

        active_edges, skipped_edges = (
            self.graph.active_edges(plan)
        )

        for node_id in active_node_ids:
            round_records.setdefault(node_id, [])
            tier_sets.setdefault(node_id, set())

        for round_index in range(start_round, end_round):
            # All agents in a round read the same previous-round
            # snapshot.
            current_outputs: Dict[str, str] = {}

            for node_id in active_node_ids:
                node = self.graph.nodes[node_id]

                context = self._build_context(
                    node_id=node_id,
                    previous_outputs=previous_outputs,
                    active_edges=active_edges,
                )

                if round_index == 0 and node.probe_model is not None:
                    response = node.probe_model(task, context)
                    model_tier = "expensive"
                    cost_weight = node.expensive_cost_weight
                elif node_id in plan.quantized_nodes:
                    response = node.cheap_model(task, context)
                    model_tier = "cheap"
                    cost_weight = node.cheap_cost_weight
                else:
                    response = node.expensive_model(task, context)
                    model_tier = "expensive"
                    cost_weight = node.expensive_cost_weight

                tier_sets[node_id].add(model_tier)

                serialized_context = "\n".join(
                    f"{key}: {value}"
                    for key, value in context.items()
                )

                model_input = (
                    f"Task:\n{task}\n\n"
                    f"Agent role:\n{node.description}\n\n"
                    f"Round: {round_index + 1}\n\n"
                    f"Context:\n{serialized_context}"
                )

                input_tokens = (
                    response.input_tokens
                    if response.input_tokens is not None
                    else estimate_tokens(model_input)
                )

                output_tokens = (
                    response.output_tokens
                    if response.output_tokens is not None
                    else estimate_tokens(response.text)
                )

                raw_tokens = input_tokens + output_tokens
                weighted_cost = raw_tokens * cost_weight

                current_outputs[node_id] = response.text

                round_records[node_id].append(
                    NodeRoundExecution(
                        round_index=round_index,
                        output=response.text,
                        input_tokens=input_tokens,
                        output_tokens=output_tokens,
                        raw_tokens=raw_tokens,
                        weighted_cost=weighted_cost,
                    )
                )

            previous_outputs = current_outputs

        return self._build_result(
            plan=plan,
            previous_outputs=previous_outputs,
            round_records=round_records,
            tier_sets=tier_sets,
            skipped_edges=skipped_edges,
        )

    def _build_result(
        self,
        plan: ExecutionPlan,
        previous_outputs: Dict[str, str],
        round_records: Dict[
            str,
            List[NodeRoundExecution],
        ],
        tier_sets: Dict[str, Set[str]],
        skipped_edges: Set[str],
    ) -> ExecutionResult:
        node_executions: Dict[str, NodeExecution] = {}

        for node_id, records in round_records.items():
            if not records:
                continue

            tiers = tier_sets.get(node_id, set())

            if len(tiers) == 1:
                model_tier = next(iter(tiers))
            elif tiers:
                model_tier = "mixed"
            else:
                model_tier = "unknown"

            node_executions[node_id] = NodeExecution(
                node_id=node_id,
                model_tier=model_tier,
                output=records[-1].output,
                input_tokens=sum(
                    record.input_tokens
                    for record in records
                ),
                output_tokens=sum(
                    record.output_tokens
                    for record in records
                ),
                raw_tokens=sum(
                    record.raw_tokens
                    for record in records
                ),
                weighted_cost=sum(
                    record.weighted_cost
                    for record in records
                ),
                rounds=records,
            )

        final_output = self._select_final_output(
            previous_outputs
        )

        return ExecutionResult(
            final_output=final_output,
            node_executions=node_executions,
            skipped_nodes=set(plan.pruned_nodes),
            skipped_edges=set(skipped_edges),
            total_raw_tokens=sum(
                execution.raw_tokens
                for execution in node_executions.values()
            ),
            total_weighted_cost=sum(
                execution.weighted_cost
                for execution in node_executions.values()
            ),
        )

    def _build_context(
        self,
        node_id: str,
        previous_outputs: Dict[str, str],
        active_edges,
    ) -> Dict[str, str]:
        context: Dict[str, str] = {}

        if (
            self.include_self_history
            and node_id in previous_outputs
        ):
            context["self/previous_round"] = (
                previous_outputs[node_id]
            )

        for edge in active_edges:
            if node_id not in edge.members:
                continue

            for peer_id in edge.members:
                if peer_id == node_id:
                    continue

                if peer_id not in previous_outputs:
                    continue

                context[
                    f"{edge.edge_id}/{peer_id}"
                ] = previous_outputs[peer_id]

        return context

    def _select_final_output(
        self,
        outputs: Dict[str, str],
    ) -> str:
        output_node_id = self.graph.output_node_id

        if (
            output_node_id is not None
            and output_node_id in outputs
        ):
            return outputs[output_node_id]

        if not outputs:
            return ""

        last_node_id = next(reversed(outputs))
        return outputs[last_node_id]
