import argparse
from pathlib import Path

import torch

from data import load_jsonl
from embeddings import SentenceTransformerEmbedding
from eval import build_evaluator
from executor import AgentExecutor
from graph_factory import build_agent_graph
from policies import AgentPrunePolicy, FeatureBuilder
from training import PruneTrainer


FILE_PATH = Path(__file__).resolve()
PRUNE_PATH = FILE_PATH.parent.parent.parent / "models" / "prune.pt"
DATA_PATH = FILE_PATH.parent.parent.parent / "data" / "raw" / "data.jsonl"
METRICS_PATH = FILE_PATH.parent.parent.parent / "runs" / "prune-pilot.jsonl"


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data",
        default=DATA_PATH,
    )
    parser.add_argument(
        "--output",
        default=PRUNE_PATH,
    )
    parser.add_argument(
        "--metrics-path",
        default=METRICS_PATH,
    )
    parser.add_argument(
        "--evaluator",
        choices=["token-f1", "chrf", "bleu", "comet", "llm"],
        default="llm",
    )
    parser.add_argument("--similarity-threshold", type=float, default=0.9)
    parser.add_argument("--gnn-layers", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=5) #20
    parser.add_argument("--samples", type=int, default=1) #2
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--cost-weight", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=7)

    return parser.parse_args()


def main():
    args = parse_args()

    torch.manual_seed(args.seed)

    graph = build_agent_graph()
    embedding = SentenceTransformerEmbedding()

    features = FeatureBuilder(
        graph=graph,
        embedding_provider=embedding,
        similarity_threshold=args.similarity_threshold,
    )

    policy = AgentPrunePolicy(
        graph=graph,
        features=features,
        hidden_dimension=args.hidden_dim,
        gnn_layers=args.gnn_layers,
    )

    executor = AgentExecutor(
        graph=graph,
        rounds=args.rounds,
    )

    evaluator = build_evaluator(args.evaluator)
    examples = load_jsonl(args.data)

    trainer = PruneTrainer(
        policy=policy,
        executor=executor,
        evaluator=evaluator,
        learning_rate=args.learning_rate,
        cost_weight=args.cost_weight,
        metrics_path=args.metrics_path
    )

    history = trainer.train(
        examples=examples,
        epochs=args.epochs,
        samples_per_example=args.samples,
    )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "policy_type": "output_pair_hypergraph_gnn",
            "node_ids": list(graph.nodes),
            "edge_ids": list(graph.edges),
            "state_dict": policy.state_dict(),
            "hidden_dimension": args.hidden_dim,
            "embedding_dimension": features.embedding_dimension,
            "gnn_layers": args.gnn_layers,
            "similarity_threshold": args.similarity_threshold,
            "rounds": args.rounds,
            "history": [
                metric.__dict__
                for metric in history
            ],
        },
        output,
    )

    print(f"Saved prune policy to {output}")


if __name__ == "__main__":
    main()
