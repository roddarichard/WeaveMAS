"""Paired evaluation of the optimized multi-agent workflow and one LLM."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict

import torch

from client import (
    EDITOR_MODEL,
    EXPENSIVE_MODEL,
    CHEAP_MODEL,
    LLM_EVALUATOR_MODEL,
    SINGLE_AGENT_MODEL,
    TRANSLATOR_MODEL,
    build_editor_task,
    build_judge_task,
    load_prompt,
    require_model,
    run_editor,
    run_single_agent as generate_single_agent,
    source_from_task,
    translate_independently,
)
from data import load_jsonl
from embeddings import SentenceTransformerEmbedding
from eval import LLMJudgeEvaluator, build_evaluator
from executor import AgentExecutor, estimate_tokens
from graph_factory import build_agent_graph
from policies import AgentPrunePolicy, AgentQuantPolicy, FeatureBuilder


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PRUNE = ROOT / "models" / "prune.pt"
DEFAULT_QUANT = ROOT / "models" / "quant.pt"
DATA = ROOT / "data" / "raw" / "test.jsonl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare paired multi-agent versus single-agent outputs, "
            "automatic scores, and a blinded human-rating sheet."
        )
    )
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--prune-checkpoint", type=Path, default=DEFAULT_PRUNE)
    parser.add_argument("--quant-checkpoint", type=Path, default=DEFAULT_QUANT)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "runs" / "system-vs-single-agent-dimensions.jsonl",
    )
    parser.add_argument(
        "--blind-output",
        type=Path,
        default=ROOT / "runs" / "system-vs-single-agent-blind-dimensions.jsonl",
    )
    parser.add_argument(
        "--key-output",
        type=Path,
        default=ROOT / "runs" / "system-vs-single-agent-key-dimensions.jsonl",
    )
    parser.add_argument(
        "--evaluator",
        choices=["token-f1", "chrf", "bleu", "comet", "llm"],
        default="llm",
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def check_output_paths(paths: list[Path]) -> None:
    resolved = [path.resolve() for path in paths]
    if len(set(resolved)) != len(resolved):
        raise ValueError("Output, blind sheet, and key must use different paths.")

    existing = [path for path in paths if path.exists()]
    if existing:
        names = ", ".join(str(path) for path in existing)
        raise FileExistsError(
            f"Refusing to overwrite experiment files: {names}"
        )


def load_system(args: argparse.Namespace):
    prune_checkpoint = torch.load(args.prune_checkpoint, map_location="cpu")
    quant_checkpoint = torch.load(args.quant_checkpoint, map_location="cpu")

    if (
        prune_checkpoint["embedding_dimension"]
        != quant_checkpoint["embedding_dimension"]
    ):
        raise ValueError("Prune and quant checkpoints use different embedding dimensions.")

    graph = build_agent_graph(judge_temperature=args.temperature)
    node_ids = list(graph.nodes)
    edge_ids = list(graph.edges)
    for name, checkpoint in (
        ("prune", prune_checkpoint),
        ("quant", quant_checkpoint),
    ):
        if (
            checkpoint.get("node_ids") != node_ids
            or checkpoint.get("edge_ids") != edge_ids
        ):
            raise ValueError(
                f"The {name} checkpoint does not match the current judge graph."
            )

    embedding = SentenceTransformerEmbedding()
    features = FeatureBuilder(
        graph=graph,
        embedding_provider=embedding,
        similarity_threshold=prune_checkpoint["similarity_threshold"],
    )
    prune_policy = AgentPrunePolicy(
        graph=graph,
        features=features,
        hidden_dimension=prune_checkpoint["hidden_dimension"],
        gnn_layers=prune_checkpoint.get("gnn_layers", 2),
    )
    quant_policy = AgentQuantPolicy(
        graph=graph,
        features=features,
        hidden_dimension=quant_checkpoint["hidden_dimension"],
        gnn_layers=quant_checkpoint.get("gnn_layers", 2),
    )
    prune_policy.load_state_dict(prune_checkpoint["state_dict"])
    quant_policy.load_state_dict(quant_checkpoint["state_dict"])
    prune_policy.eval()
    quant_policy.eval()

    executor = AgentExecutor(
        graph=graph,
        rounds=prune_checkpoint["rounds"],
    )
    return prune_policy, quant_policy, executor


def count_calls(result) -> int:
    return sum(
        len(execution.rounds)
        for execution in result.node_executions.values()
    )


def estimate_request_tokens(system: str, user: str, output: str) -> int:
    return estimate_tokens(f"{system}\n\n{user}") + estimate_tokens(output)


def score_output(evaluator, example, translation: str):
    if isinstance(evaluator, LLMJudgeEvaluator):
        return evaluator.evaluate_with_details(example, translation)
    return float(evaluator(example, translation)), None


def run_multi_agent(
    example,
    evaluator,
    prune_policy,
    quant_policy,
    executor,
    temperature: float,
) -> Dict[str, Any]:
    source = example.source or source_from_task(example.task)
    translations = translate_independently(
        source,
        count=3,
        temperature=temperature,
    )
    judge_task = build_judge_task(source, translations)
    probe_result = executor.probe(judge_task)
    probe_outputs = {
        node_id: execution.output
        for node_id, execution in probe_result.node_executions.items()
    }

    with torch.no_grad():
        prune_sample = prune_policy.sample_plan(
            agent_outputs=probe_outputs,
            node_executions=probe_result.node_executions,
            deterministic=True,
        )
        quant_sample = quant_policy.sample_plan(
            agent_outputs=probe_outputs,
            node_executions=probe_result.node_executions,
            base_plan=prune_sample.plan,
            deterministic=True,
        )

    if quant_sample.plan.quantized_nodes:
        require_model(CHEAP_MODEL)
    result = executor.continue_from_probe(
        task=judge_task,
        probe_result=probe_result,
        plan=quant_sample.plan,
    )
    judge_outputs = {
        node_id: execution.output
        for node_id, execution in result.node_executions.items()
    }
    translation = run_editor(
        source=source,
        translations=translations,
        judge_outputs=judge_outputs,
        temperature=temperature,
    )
    quality, dimension_scores = score_output(
        evaluator,
        example,
        translation,
    )

    translator_prompt = load_prompt("translator.txt")
    translator_tokens = sum(
        estimate_request_tokens(translator_prompt, source, draft)
        for draft in translations.values()
    )
    editor_prompt = load_prompt("editor.txt")
    editor_task = build_editor_task(source, translations, judge_outputs)
    editor_tokens = estimate_request_tokens(editor_prompt, editor_task, translation)
    judge_calls = count_calls(result)

    return {
        "translation": translation,
        "blind_rating": quality,
        "blind_rating_dimensions": dimension_scores,
        "model_calls": 3 + judge_calls + 1,
        "estimated_total_tokens": (
            translator_tokens + result.total_raw_tokens + editor_tokens
        ),
        "judge_graph_calls": judge_calls,
        "judge_graph_estimated_tokens": result.total_raw_tokens,
        "judge_graph_weighted_cost": result.total_weighted_cost,
        "translations": translations,
        "judge_outputs": judge_outputs,
        "pruned_nodes": sorted(quant_sample.plan.pruned_nodes),
        "quantized_nodes": sorted(quant_sample.plan.quantized_nodes),
    }


def run_single_agent(
    example,
    evaluator,
    temperature: float,
) -> Dict[str, Any]:
    source = example.source or source_from_task(example.task)
    model = require_model(SINGLE_AGENT_MODEL)
    prompt = load_prompt("single_agent.txt")
    translation = generate_single_agent(
        source,
        model=model,
        temperature=temperature,
    )
    quality, dimension_scores = score_output(
        evaluator,
        example,
        translation,
    )
    return {
        "translation": translation,
        "blind_rating": quality,
        "blind_rating_dimensions": dimension_scores,
        "model_calls": 1,
        "estimated_total_tokens": estimate_request_tokens(
            prompt,
            source,
            translation,
        ),
        "model": model,
    }


def create_blind_pair(
    item_id: str,
    source: str,
    multi_agent_text: str,
    single_agent_text: str,
    rng: random.Random,
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    if rng.choice((True, False)):
        translation_a, translation_b = multi_agent_text, single_agent_text
        condition_a, condition_b = "multi_agent", "single_agent"
    else:
        translation_a, translation_b = single_agent_text, multi_agent_text
        condition_a, condition_b = "single_agent", "multi_agent"

    rating_template = {
        "accuracy": None,
        "fluency": None,
        "terminology": None,
        "style": None,
    }
    blind_record = {
        "item_id": item_id,
        "source": source,
        "translation_a": translation_a,
        "translation_b": translation_b,
        "rating_scale": "1 to 5; higher is better",
        "rating_instructions": (
            "Rate each translation independently on the four dimensions, "
            "then set preferred_overall to a, b, or tie. Do not infer "
            "which system produced either translation."
        ),
        "rating_criteria": {
            "accuracy": "faithfulness to the Chinese meaning and imagery",
            "fluency": "natural, grammatical English",
            "terminology": "accurate and consistent names and cultural terms",
            "style": "preservation of tone, form, and poetic effect",
        },
        "ratings": {
            "a": dict(rating_template),
            "b": dict(rating_template),
            "preferred_overall": None,
        },
    }
    key_record = {
        "item_id": item_id,
        "translation_a_condition": condition_a,
        "translation_b_condition": condition_b,
    }
    return blind_record, key_record


def summarize_pairs(
    records: list[Dict[str, Any]],
    seed: int,
    bootstrap_samples: int = 2000,
) -> Dict[str, Any]:
    if not records:
        raise ValueError("Cannot summarize an empty comparison.")

    def average(values: list[float]) -> float:
        return sum(values) / len(values)

    per_example: Dict[int, list[float]] = {}
    for record in records:
        per_example.setdefault(record["example_index"], []).append(
            record["rating_difference_multi_minus_single"]
        )
    example_differences = [average(values) for values in per_example.values()]

    confidence_interval = None
    if len(example_differences) >= 2:
        bootstrap_rng = random.Random(seed + 1)
        bootstrapped = []
        for _ in range(bootstrap_samples):
            sample = [
                bootstrap_rng.choice(example_differences)
                for _ in example_differences
            ]
            bootstrapped.append(average(sample))
        bootstrapped.sort()
        lower = int(0.025 * (len(bootstrapped) - 1))
        upper = int(0.975 * (len(bootstrapped) - 1))
        confidence_interval = [bootstrapped[lower], bootstrapped[upper]]

    example_wins = sum(value > 1e-9 for value in example_differences)
    example_losses = sum(value < -1e-9 for value in example_differences)
    example_ties = len(example_differences) - example_wins - example_losses
    token_ratios = [
        record["multi_agent"]["estimated_total_tokens"]
        / max(record["single_agent"]["estimated_total_tokens"], 1)
        for record in records
    ]
    call_ratios = [
        record["multi_agent"]["model_calls"]
        / record["single_agent"]["model_calls"]
        for record in records
    ]

    dimension_scores = None
    dimension_differences = None
    if all(
        isinstance(record["multi_agent"].get("blind_rating_dimensions"), dict)
        and isinstance(record["single_agent"].get("blind_rating_dimensions"), dict)
        for record in records
    ):
        dimensions = LLMJudgeEvaluator.DIMENSIONS
        dimension_scores = {
            condition: {
                dimension: average(
                    [
                        record[condition]["blind_rating_dimensions"][dimension]
                        for record in records
                    ]
                )
                for dimension in dimensions
            }
            for condition in ("multi_agent", "single_agent")
        }
        dimension_differences = {
            dimension: average(
                [
                    record["multi_agent"]["blind_rating_dimensions"][dimension]
                    - record["single_agent"]["blind_rating_dimensions"][dimension]
                    for record in records
                ]
            )
            for dimension in dimensions
        }

    return {
        "record_type": "paired_summary",
        "poems": len(per_example),
        "paired_outputs": len(records),
        "mean_multi_agent_rating": average(
            [record["multi_agent"]["blind_rating"] for record in records]
        ),
        "mean_single_agent_rating": average(
            [record["single_agent"]["blind_rating"] for record in records]
        ),
        "mean_dimension_scores": dimension_scores,
        "mean_dimension_differences_multi_minus_single": dimension_differences,
        "mean_rating_difference_multi_minus_single": average(
            example_differences
        ),
        "poem_cluster_bootstrap_95_percent_ci": confidence_interval,
        "poems_multi_agent_wins": example_wins,
        "poems_single_agent_wins": example_losses,
        "poems_tied": example_ties,
        "mean_estimated_token_ratio_multi_over_single": average(token_ratios),
        "mean_model_call_ratio_multi_over_single": average(call_ratios),
        "uncertainty_note": (
            "Confidence interval resamples poems, averaging repeats within "
            "each poem; it is omitted when fewer than two poems are present."
        ),
    }


def main() -> None:
    args = parse_args()
    if args.repeats < 1:
        raise ValueError("--repeats must be at least one.")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive when provided.")

    paths = [args.output, args.blind_output, args.key_output]
    check_output_paths(paths)
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    rng = random.SystemRandom()
    examples = load_jsonl(str(args.data))
    if args.limit is not None:
        examples = examples[: args.limit]
    if not examples:
        raise ValueError("No examples remain for comparison.")

    prune_policy, quant_policy, executor = load_system(args)
    evaluator = build_evaluator(args.evaluator)
    config = {
        "record_type": "experiment_config",
        "data": str(args.data),
        "examples": len(examples),
        "repeats": args.repeats,
        "evaluator": args.evaluator,
        "evaluator_model": (
            LLM_EVALUATOR_MODEL if args.evaluator == "llm" else None
        ),
        "evaluator_dimensions": (
            list(LLMJudgeEvaluator.DIMENSIONS)
            if args.evaluator == "llm"
            else None
        ),
        "evaluator_dimension_scale": (
            "integer 1 to 5"
            if args.evaluator == "llm"
            else None
        ),
        "single_agent_model": require_model(SINGLE_AGENT_MODEL),
        "translator_model": require_model(TRANSLATOR_MODEL),
        "judge_model": require_model(EXPENSIVE_MODEL),
        "cheap_judge_model": CHEAP_MODEL or None,
        "editor_model": require_model(EDITOR_MODEL),
        "temperature": args.temperature,
        "seed": args.seed,
        "prune_checkpoint": str(args.prune_checkpoint),
        "quant_checkpoint": str(args.quant_checkpoint),
        "rating_blinding": (
            "automatic evaluator receives only the example and one output; "
            "human sheet has randomized A/B order and no condition labels"
        ),
        "cost_note": (
            "Token totals are approximate; evaluator calls are excluded. "
            "Judge graph weighted cost is reported separately."
        ),
    }

    with (
        args.output.open("x", encoding="utf-8") as results_file,
        args.blind_output.open("x", encoding="utf-8") as blind_file,
        args.key_output.open("x", encoding="utf-8") as key_file,
    ):
        results_file.write(json.dumps(config, ensure_ascii=False) + "\n")
        paired_records = []
        blind_records = []
        key_records = []
        for example_index, example in enumerate(examples):
            source = example.source or source_from_task(example.task)
            for repeat_index in range(args.repeats):
                multi_agent = run_multi_agent(
                    example=example,
                    evaluator=evaluator,
                    prune_policy=prune_policy,
                    quant_policy=quant_policy,
                    executor=executor,
                    temperature=args.temperature,
                )
                single_agent = run_single_agent(
                    example=example,
                    evaluator=evaluator,
                    temperature=args.temperature,
                )
                item_id = (
                    f"item-{example_index + 1:04d}-"
                    f"repeat-{repeat_index + 1:03d}"
                )
                result_record = {
                    "record_type": "paired_result",
                    "item_id": item_id,
                    "example_index": example_index,
                    "repeat_index": repeat_index,
                    "source": source,
                    "reference": example.reference,
                    "multi_agent": multi_agent,
                    "single_agent": single_agent,
                    "rating_difference_multi_minus_single": (
                        multi_agent["blind_rating"]
                        - single_agent["blind_rating"]
                    ),
                }
                blind_record, key_record = create_blind_pair(
                    item_id=item_id,
                    source=source,
                    multi_agent_text=multi_agent["translation"],
                    single_agent_text=single_agent["translation"],
                    rng=rng,
                )
                results_file.write(
                    json.dumps(result_record, ensure_ascii=False) + "\n"
                )
                paired_records.append(result_record)
                blind_records.append(blind_record)
                key_records.append(key_record)
        rng.shuffle(blind_records)
        key_by_id = {record["item_id"]: record for record in key_records}
        for blind_record in blind_records:
            blind_file.write(
                json.dumps(blind_record, ensure_ascii=False) + "\n"
            )
            key_file.write(
                json.dumps(
                    key_by_id[blind_record["item_id"]],
                    ensure_ascii=False,
                )
                + "\n"
            )
        results_file.write(
            json.dumps(
                summarize_pairs(paired_records, args.seed),
                ensure_ascii=False,
            )
            + "\n"
        )


if __name__ == "__main__":
    main()
