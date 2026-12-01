import argparse
import json
from pathlib import Path

import torch

from client import (
    build_judge_task,
    run_editor,
    source_from_task,
    translate_independently,
)
from embeddings import SentenceTransformerEmbedding
from executor import AgentExecutor
from graph_factory import build_agent_graph
from policies import (
    AgentPrunePolicy,
    AgentQuantPolicy,
    FeatureBuilder,
)


FILE_PATH = Path(__file__).resolve()
PRUNE_PATH = FILE_PATH.parent.parent.parent / "models" / "prune.pt"
QUANT_PATH = FILE_PATH.parent.parent.parent / "models" / "quant.pt"
RESULT_PATH = FILE_PATH.parent.parent.parent / "runs" / "inference-pilot.json"


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--task", required=True)
    parser.add_argument("--prune-checkpoint", default=PRUNE_PATH)
    parser.add_argument("--quant-checkpoint", default=QUANT_PATH)

    return parser.parse_args()


def main():
    args = parse_args()

    prune_checkpoint = torch.load(
        args.prune_checkpoint,
        map_location="cpu",
    )

    quant_checkpoint = torch.load(
        args.quant_checkpoint,
        map_location="cpu",
    )

    if (
        prune_checkpoint["embedding_dimension"]
        != quant_checkpoint["embedding_dimension"]
    ):
        raise ValueError(
            "Prune and quant checkpoints use different "
            "embedding dimensions."
        )

    graph = build_agent_graph()
    expected_nodes = list(graph.nodes)
    expected_edges = list(graph.edges)
    for name, checkpoint in (
        ("prune", prune_checkpoint),
        ("quant", quant_checkpoint),
    ):
        if (
            checkpoint.get("node_ids") != expected_nodes
            or checkpoint.get("edge_ids") != expected_edges
        ):
            raise ValueError(
                f"The {name} checkpoint does not match the judge-only "
                "graph. Retrain both policies for this role layout."
            )

    embedding = SentenceTransformerEmbedding()

    features = FeatureBuilder(
        graph=graph,
        embedding_provider=embedding,
        similarity_threshold=(
            prune_checkpoint[
                "similarity_threshold"
            ]
        ),
    )

    prune_policy = AgentPrunePolicy(
        graph=graph,
        features=features,
        hidden_dimension=prune_checkpoint[
            "hidden_dimension"
        ],
        gnn_layers=prune_checkpoint.get(
            "gnn_layers",
            2,
        ),
    )

    quant_policy = AgentQuantPolicy(
        graph=graph,
        features=features,
        hidden_dimension=quant_checkpoint[
            "hidden_dimension"
        ],
        gnn_layers=quant_checkpoint.get(
            "gnn_layers",
            2,
        ),
    )

    prune_policy.load_state_dict(
        prune_checkpoint["state_dict"]
    )
    quant_policy.load_state_dict(
        quant_checkpoint["state_dict"]
    )

    prune_policy.eval()
    quant_policy.eval()

    executor = AgentExecutor(
        graph=graph,
        rounds=prune_checkpoint["rounds"],
    )

    # Translators provide fixed input drafts outside the optimized graph.
    source = source_from_task(args.task)
    translations = translate_independently(source, count=3)
    judge_task = build_judge_task(source, translations)

    # The graph probe is the judges' initial evaluation of all drafts.
    probe_result = executor.probe(judge_task)

    probe_outputs = {
        node_id: execution.output
        for node_id, execution
        in probe_result.node_executions.items()
    }

    with torch.no_grad():
        # Stage 2: identify similar-output pairs and decide whether
        # one member should be removed.
        prune_sample = prune_policy.sample_plan(
            agent_outputs=probe_outputs,
            node_executions=(
                probe_result.node_executions
            ),
            deterministic=True,
        )

        # Stage 3: choose cheap/expensive models for remaining rounds.
        quant_sample = quant_policy.sample_plan(
            agent_outputs=probe_outputs,
            node_executions=probe_result.node_executions,
            base_plan=prune_sample.plan,
            deterministic=True,
        )

    # Stage 4: continue after the probe with the selected plan.
    result = executor.continue_from_probe(
        task=judge_task,
        probe_result=probe_result,
        plan=quant_sample.plan,
    )

    judge_outputs = {
        node_id: execution.output
        for node_id, execution in result.node_executions.items()
    }
    final_output = run_editor(
        source=source,
        translations=translations,
        judge_outputs=judge_outputs,
    )

    with open(RESULT_PATH, "w") as file:
        json.dump(
            {
                "probe_outputs": probe_outputs,
                "translations": translations,
                "judge_debate_outputs": judge_outputs,
                "redundancy_pair_similarities": (
                    quant_sample.plan.redundancy_pair_similarities
                ),
                "redundancy_pair_action_probabilities": (
                    quant_sample.plan.redundancy_pair_action_probabilities
                ),
                "redundancy_pair_selected_actions": (
                    quant_sample.plan.redundancy_pair_selected_actions
                ),
                "pruned_nodes": sorted(
                    quant_sample.plan.pruned_nodes
                ),
                "pruned_edges": sorted(
                    quant_sample.plan.pruned_edges
                ),
                "quantized_nodes": sorted(
                    quant_sample.plan.quantized_nodes
                ),
                "node_keep_probabilities": (
                    quant_sample.plan
                    .node_keep_probabilities
                ),
                "edge_keep_probabilities": (
                    quant_sample.plan
                    .edge_keep_probabilities
                ),
                "quantization_probabilities": (
                    quant_sample.plan
                    .quantization_probabilities
                ),
                "probe_raw_tokens": (
                    probe_result.total_raw_tokens
                ),
                "probe_weighted_cost": (
                    probe_result.total_weighted_cost
                ),
                "total_raw_tokens": (
                    result.total_raw_tokens
                ),
                "total_weighted_cost": (
                    result.total_weighted_cost
                ),
                "final_output": final_output,
            },
            file,
            ensure_ascii=False,
            indent=4,
        )


if __name__ == "__main__":
    main()
