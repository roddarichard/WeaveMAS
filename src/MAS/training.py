from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch

from eval import QualityEvaluator
from client import (
    build_judge_task,
    run_editor,
    source_from_task,
    translate_independently,
)
from executor import AgentExecutor
from policies import AgentPrunePolicy, AgentQuantPolicy
from structures import (
    ExecutionPlan,
    ExecutionResult,
    TrainingExample,
)


@dataclass
class Baseline:
    quality: float
    cost: float
    probe_result: ExecutionResult
    raw_tokens: Optional[float] = None
    model_calls: Optional[int] = None
    source: str = ""
    translations: Dict[str, str] = field(default_factory=dict)
    judge_task: str = ""
    judge_outputs: Dict[str, List[Dict[str, Any]]] = field(
        default_factory=dict
    )
    editor_output: str = ""
    no_debate_quality: float = 0.0
    no_debate_editor_output: str = ""


@dataclass
class RolloutMetrics:
    # Existing common fields remain unchanged.
    stage: str
    epoch: int
    example_index: int
    sample_index: int

    quality: float
    baseline_quality: float
    quality_retention: Optional[float]
    quality_violation: float

    weighted_cost: float
    baseline_weighted_cost: float
    cost_ratio: Optional[float]

    raw_tokens: Optional[float]
    baseline_raw_tokens: Optional[float]
    raw_token_ratio: Optional[float]

    model_calls: Optional[int]
    baseline_model_calls: Optional[int]
    model_calls_saved: Optional[int]

    reward: float
    advantage: float
    entropy: float

    policy_updated: bool
    empty_final_output: bool
    large_quality_regression: bool

    # Existing prune fields.
    candidate_pair_count: Optional[int] = None
    nodes_pruned: Optional[int] = None

    keep_both_count: Optional[int] = None
    remove_left_count: Optional[int] = None
    remove_right_count: Optional[int] = None

    removed_node_ids: List[str] = field(
        default_factory=list
    )

    # Quantization-specific fields.
    nodes_quantized: Optional[int] = None

    quantized_node_ids: List[str] = field(
        default_factory=list
    )

    # Text artifacts for inspecting each rollout against its baseline.
    judge_outputs: Dict[str, List[Dict[str, Any]]] = field(
        default_factory=dict
    )
    baseline_judge_outputs: Dict[str, List[Dict[str, Any]]] = field(
        default_factory=dict
    )
    editor_output: str = ""
    baseline_editor_output: str = ""
    no_debate_editor_output: str = ""
    blind_rating: Optional[float] = None
    no_debate_blind_rating: Optional[float] = None
    debate_blind_rating_delta: Optional[float] = None
    baseline_debate_blind_rating_delta: Optional[float] = None
    debate_evidence_item_count: int = 0
    debate_new_evidence_count: int = 0
    debate_self_reported_new_evidence_count: int = 0
    debate_score_change_count: int = 0
    debate_recommendation_change_count: int = 0
    debate_parsed_turn_count: int = 0
    debate_unparsed_turn_count: int = 0


@dataclass
class EpochMetrics:
    # Existing fields remain unchanged.
    epoch: int

    average_quality: float
    average_baseline_quality: float
    average_quality_retention: Optional[float]

    average_weighted_cost: float
    average_cost_ratio: float
    average_raw_token_ratio: Optional[float]
    average_model_calls_saved: Optional[float]

    average_reward: float
    average_entropy: float

    average_candidate_pairs: Optional[float]
    pruning_rate: Optional[float]
    average_nodes_pruned: Optional[float]

    keep_both_rate: Optional[float]
    remove_left_rate: Optional[float]
    remove_right_rate: Optional[float]

    policy_update_rate: float
    empty_output_count: int
    large_quality_regression_count: int
    no_policy_update_count: int

    removal_count_by_node: Dict[str, int]

    # Better quality-constraint metrics.
    aggregate_quality_retention: Optional[float] = None
    minimum_quality_retention: Optional[float] = None
    p10_quality_retention: Optional[float] = None
    quality_constraint_pass_rate: Optional[float] = None
    average_passing_cost_ratio: Optional[float] = None

    # Quantization-specific epoch metrics.
    average_nodes_quantized: Optional[float] = None

    quantization_count_by_node: Dict[str, int] = field(
        default_factory=dict
    )

    # Debate contribution and paired blind-rating diagnostics.
    average_blind_rating: Optional[float] = None
    average_no_debate_blind_rating: Optional[float] = None
    average_debate_blind_rating_delta: Optional[float] = None
    debate_blind_win_rate: Optional[float] = None
    average_baseline_debate_blind_rating_delta: Optional[float] = None
    baseline_debate_blind_win_rate: Optional[float] = None
    average_debate_evidence_items: Optional[float] = None
    average_debate_new_evidence: Optional[float] = None
    average_debate_self_reported_new_evidence: Optional[float] = None
    average_debate_score_changes: Optional[float] = None
    average_debate_recommendation_changes: Optional[float] = None
    debate_structured_turn_rate: Optional[float] = None


class RewardBaseline:
    def __init__(self, momentum: float = 0.9):
        self.momentum = momentum
        self.value = 0.0
        self.initialized = False

    def advantage(self, reward: float) -> float:
        if not self.initialized:
            self.value = reward
            self.initialized = True
            return 0.0

        advantage = reward - self.value

        self.value = (
            self.momentum * self.value
            + (1.0 - self.momentum) * reward
        )

        return advantage


class MetricsRecorder:
    """Writes rollout and epoch records as JSON Lines."""

    def __init__(
        self,
        output_path: Optional[str],
    ):
        self.output_path = (
            Path(output_path)
            if output_path
            else None
        )

        if self.output_path is not None:
            self.output_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

    def write(
        self,
        record_type: str,
        payload: Any,
    ) -> None:
        if self.output_path is None:
            return

        if hasattr(payload, "__dataclass_fields__"):
            data = asdict(payload)
        elif isinstance(payload, dict):
            data = payload
        else:
            raise TypeError(
                "Metrics payload must be a dataclass "
                "or dictionary."
            )

        stage = data.get("stage", "").lower()
        prune_metric_fields = {
            "candidate_pair_count",
            "nodes_pruned",
            "keep_both_count",
            "remove_left_count",
            "remove_right_count",
            "removed_node_ids",
            "average_candidate_pairs",
            "pruning_rate",
            "average_nodes_pruned",
            "keep_both_rate",
            "remove_left_rate",
            "remove_right_rate",
            "removal_count_by_node",
        }
        quant_metric_fields = {
            "nodes_quantized",
            "quantized_node_ids",
            "average_nodes_quantized",
            "quantization_count_by_node",
        }

        fields_to_remove = (
            quant_metric_fields
            if stage == "prune"
            else prune_metric_fields
            if stage == "quant"
            else set()
        )
        data = {
            key: value
            for key, value in data.items()
            if key not in fields_to_remove
        }

        record = {
            "record_type": record_type,
            **data,
        }

        with self.output_path.open(
            "a",
            encoding="utf-8",
        ) as file:
            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                )
                + "\n"
            )


def result_model_calls(
    result: ExecutionResult,
) -> Optional[int]:
    """Counts model calls from the recorded per-node rounds."""

    node_executions = result.node_executions
    if isinstance(node_executions, dict):
        count = 0
        for execution in node_executions.values():
            rounds = execution.rounds
            if rounds is not None:
                count += len(rounds)

        return count
    else:
        return None


def action_counts(
    sample: Any,
) -> Dict[str, Optional[int]]:
    actions = sample.plan.redundancy_pair_selected_actions

    if isinstance(actions, dict):
        actions = actions.values()

    counts: Counter[str] = Counter()

    for action in actions:
        counts[action] += 1

    return {
        "keep_both": counts["keep_both"],
        "remove_left": counts["remove_left"],
        "remove_right": counts["remove_right"],
    }


def safe_ratio(
    numerator: Optional[float],
    denominator: Optional[float],
) -> Optional[float]:
    if (
        numerator is None
        or denominator is None
        or abs(denominator) < 1e-8
    ):
        return None

    return numerator / denominator


def optional_average(
    values: Sequence[Optional[float]],
) -> Optional[float]:
    available = [
        value
        for value in values
        if value is not None
    ]

    if not available:
        return None

    return sum(available) / len(available)

def percentile(
    values: Sequence[float],
    quantile: float,
) -> Optional[float]:
    """Linearly interpolated percentile for values in [0, 1]."""

    if not values:
        return None

    ordered = sorted(float(value) for value in values)

    if len(ordered) == 1:
        return ordered[0]

    position = quantile * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)

    if lower == upper:
        return ordered[lower]

    fraction = position - lower

    return (
        ordered[lower] * (1.0 - fraction)
        + ordered[upper] * fraction
    )


def summarize_epoch(
    epoch: int,
    rollouts: Sequence[RolloutMetrics],
) -> EpochMetrics:
    if not rollouts:
        raise ValueError(
            "Cannot summarize an empty epoch."
        )

    rollout_count = len(rollouts)

    candidate_counts = [
        rollout.candidate_pair_count
        for rollout in rollouts
        if rollout.candidate_pair_count is not None
    ]
    nodes_pruned = [
        rollout.nodes_pruned
        for rollout in rollouts
        if rollout.nodes_pruned is not None
    ]

    keep_counts = [
        rollout.keep_both_count
        for rollout in rollouts
        if rollout.keep_both_count is not None
    ]
    remove_left_counts = [
        rollout.remove_left_count
        for rollout in rollouts
        if rollout.remove_left_count is not None
    ]
    remove_right_counts = [
        rollout.remove_right_count
        for rollout in rollouts
        if rollout.remove_right_count is not None
    ]

    total_recorded_actions = (
        sum(keep_counts)
        + sum(remove_left_counts)
        + sum(remove_right_counts)
    )

    removal_count_by_node: Counter[str] = Counter()

    quantization_count_by_node: Counter[str] = Counter()

    for rollout in rollouts:
        removal_count_by_node.update(
            rollout.removed_node_ids
        )

        quantization_count_by_node.update(
            rollout.quantized_node_ids
        )

    quality_retentions = [
        rollout.quality_retention
        for rollout in rollouts
        if rollout.quality_retention is not None
    ]

    passing_rollouts = [
        rollout
        for rollout in rollouts
        if not rollout.large_quality_regression
    ]

    quant_rollouts = [
        rollout
        for rollout in rollouts
        if (
            rollout.nodes_quantized is not None
        )
    ]

    average_cost_ratio = optional_average(
        [
            rollout.cost_ratio
            for rollout in rollouts
        ]
    )

    if average_cost_ratio is None:
        raise ValueError(
            "Every rollout must expose a cost ratio."
        )

    return EpochMetrics(
        epoch=epoch,
        average_quality=sum(
            item.quality
            for item in rollouts
        ) / rollout_count,
        average_baseline_quality=sum(
            item.baseline_quality
            for item in rollouts
        ) / rollout_count,
        average_quality_retention=optional_average(
            [
                item.quality_retention
                for item in rollouts
            ]
        ),
        average_weighted_cost=sum(
            item.weighted_cost
            for item in rollouts
        ) / rollout_count,
        average_cost_ratio=average_cost_ratio,
        average_raw_token_ratio=optional_average(
            [
                item.raw_token_ratio
                for item in rollouts
            ]
        ),
        average_model_calls_saved=optional_average(
            [
                float(item.model_calls_saved)
                if item.model_calls_saved is not None
                else None
                for item in rollouts
            ]
        ),
        average_reward=sum(
            item.reward
            for item in rollouts
        ) / rollout_count,
        average_entropy=sum(
            item.entropy
            for item in rollouts
        ) / rollout_count,
        average_candidate_pairs=(
            sum(candidate_counts) / len(candidate_counts)
            if candidate_counts
            else None
        ),
        pruning_rate=(
            sum(count > 0 for count in nodes_pruned)
            / len(nodes_pruned)
            if nodes_pruned
            else None
        ),
        average_nodes_pruned=(
            sum(nodes_pruned) / len(nodes_pruned)
            if nodes_pruned
            else None
        ),
        keep_both_rate=(
            sum(keep_counts) / total_recorded_actions
            if total_recorded_actions
            else None
        ),
        remove_left_rate=(
            sum(remove_left_counts)
            / total_recorded_actions
            if total_recorded_actions
            else None
        ),
        remove_right_rate=(
            sum(remove_right_counts)
            / total_recorded_actions
            if total_recorded_actions
            else None
        ),
        policy_update_rate=sum(
            item.policy_updated
            for item in rollouts
        ) / rollout_count,
        empty_output_count=sum(
            item.empty_final_output
            for item in rollouts
        ),
        large_quality_regression_count=sum(
            item.large_quality_regression
            for item in rollouts
        ),
        no_policy_update_count=sum(
            not item.policy_updated
            for item in rollouts
        ),
        removal_count_by_node=dict(
            removal_count_by_node
        ),

        # Quality-constraint metrics.
        aggregate_quality_retention=safe_ratio(
            sum(item.quality for item in rollouts),
            sum(
                item.baseline_quality
                for item in rollouts
            ),
        ),
        minimum_quality_retention=(
            min(quality_retentions)
            if quality_retentions
            else None
        ),
        p10_quality_retention=percentile(
            quality_retentions,
            0.10,
        ),
        quality_constraint_pass_rate=(
            len(passing_rollouts) / rollout_count
        ),
        average_passing_cost_ratio=optional_average(
            [
                item.cost_ratio
                for item in passing_rollouts
            ]
        ),

        # Quantization metrics.
        average_nodes_quantized=optional_average(
            [
                float(item.nodes_quantized)
                if item.nodes_quantized is not None
                else None
                for item in quant_rollouts
            ]
        ),
        quantization_count_by_node=dict(
            quantization_count_by_node
        ),
        average_blind_rating=optional_average(
            [rollout.blind_rating for rollout in rollouts]
        ),
        average_no_debate_blind_rating=optional_average(
            [rollout.no_debate_blind_rating for rollout in rollouts]
        ),
        average_debate_blind_rating_delta=optional_average(
            [rollout.debate_blind_rating_delta for rollout in rollouts]
        ),
        debate_blind_win_rate=(
            sum(
                rollout.debate_blind_rating_delta is not None
                and rollout.debate_blind_rating_delta > 0
                for rollout in rollouts
            ) / rollout_count
        ),
        average_baseline_debate_blind_rating_delta=optional_average(
            [
                rollout.baseline_debate_blind_rating_delta
                for rollout in rollouts
            ]
        ),
        baseline_debate_blind_win_rate=(
            sum(
                rollout.baseline_debate_blind_rating_delta is not None
                and rollout.baseline_debate_blind_rating_delta > 0
                for rollout in rollouts
            ) / rollout_count
        ),
        average_debate_evidence_items=optional_average(
            [float(rollout.debate_evidence_item_count) for rollout in rollouts]
        ),
        average_debate_new_evidence=optional_average(
            [float(rollout.debate_new_evidence_count) for rollout in rollouts]
        ),
        average_debate_self_reported_new_evidence=optional_average(
            [
                float(rollout.debate_self_reported_new_evidence_count)
                for rollout in rollouts
            ]
        ),
        average_debate_score_changes=optional_average(
            [float(rollout.debate_score_change_count) for rollout in rollouts]
        ),
        average_debate_recommendation_changes=optional_average(
            [
                float(rollout.debate_recommendation_change_count)
                for rollout in rollouts
            ]
        ),
        debate_structured_turn_rate=safe_ratio(
            sum(rollout.debate_parsed_turn_count for rollout in rollouts),
            sum(
                rollout.debate_parsed_turn_count
                + rollout.debate_unparsed_turn_count
                for rollout in rollouts
            ),
        ),
    )


def result_outputs(
    result: ExecutionResult,
) -> dict[str, str]:
    return {
        node_id: execution.output
        for node_id, execution
        in result.node_executions.items()
    }


def result_judge_outputs(
    result: ExecutionResult,
) -> Dict[str, List[Dict[str, Any]]]:
    """Keep each judge's probe and later-round texts, with round numbers."""
    return {
        node_id: [
            {
                "round": round_execution.round_index + 1,
                "output": round_execution.output,
            }
            for round_execution in execution.rounds
        ]
        for node_id, execution in result.node_executions.items()
    }


def parse_judge_json(text: str) -> Optional[Dict[str, Any]]:
    """Parse a judge's JSON object, allowing surrounding whitespace/fences."""
    candidate = text.strip()
    if candidate.startswith("```"):
        candidate = re.sub(r"^```(?:json)?\s*|\s*```$", "", candidate)

    start = candidate.find("{")
    if start < 0:
        return None

    try:
        value, _ = json.JSONDecoder().raw_decode(candidate[start:])
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def evidence_anchor(
    draft: Any,
    source_phrase: Any,
    translation_phrase: Any,
) -> Optional[tuple[str, str, str]]:
    """Normalize cited source/draft spans into a comparable evidence key."""
    if not isinstance(source_phrase, str) or not isinstance(translation_phrase, str):
        return None

    normalize = lambda value: " ".join(
        re.sub(r"[^\w]+", " ", value.casefold()).split()
    )
    draft_key = normalize(draft) if isinstance(draft, str) else ""
    source_key = normalize(source_phrase)
    translation_key = normalize(translation_phrase)
    if not draft_key or not source_key or not translation_key:
        return None
    return draft_key, source_key, translation_key


def analyze_debate_outputs(
    judge_outputs: Dict[str, List[Dict[str, Any]]],
) -> Dict[str, int]:
    """Measure first-seen cited evidence and explicit changes across turns."""
    known_evidence: set[tuple[str, str, str]] = set()

    # Seed the evidence set with every structured probe evaluation.
    for rounds in judge_outputs.values():
        for round_record in rounds:
            if round_record.get("round") != 1:
                continue
            parsed = parse_judge_json(str(round_record.get("output", "")))
            if not parsed:
                continue
            for draft in parsed.get("drafts", []):
                if not isinstance(draft, dict):
                    continue
                for item in draft.get("evidence", []):
                    if not isinstance(item, dict):
                        continue
                    anchor = evidence_anchor(
                        draft.get("draft"),
                        item.get("source_phrase"),
                        item.get("translation_phrase"),
                    )
                    if anchor is not None:
                        known_evidence.add(anchor)

    debate_turns = sorted(
        (
            int(round_record.get("round", 0)),
            judge_id,
            round_record,
        )
        for judge_id, rounds in judge_outputs.items()
        for round_record in rounds
        if int(round_record.get("round", 0)) > 1
    )

    evidence_count = 0
    new_evidence_count = 0
    self_reported_new_evidence_count = 0
    score_change_count = 0
    recommendation_change_count = 0
    parsed_turn_count = 0
    unparsed_turn_count = 0

    for _, _, round_record in debate_turns:
        parsed = parse_judge_json(str(round_record.get("output", "")))
        if parsed is None or not isinstance(parsed.get("contributions"), list):
            unparsed_turn_count += 1
            continue

        parsed_turn_count += 1
        for contribution in parsed["contributions"]:
            if not isinstance(contribution, dict):
                continue
            evidence_count += 1
            self_reported_new_evidence_count += int(
                contribution.get("new_evidence") is True
            )
            anchor = evidence_anchor(
                contribution.get("draft"),
                contribution.get("source_phrase"),
                contribution.get("translation_phrase"),
            )
            if anchor is not None and anchor not in known_evidence:
                new_evidence_count += 1
                known_evidence.add(anchor)

            score_changed = contribution.get("score_changed") is True
            score_before = contribution.get("score_before")
            score_after = contribution.get("score_after")
            if score_before is not None and score_after is not None:
                score_changed = score_changed or score_before != score_after
            score_change_count += int(score_changed)

            recommendation_changed = (
                contribution.get("recommendation_changed") is True
            )
            before = contribution.get("recommendation_before")
            after = contribution.get("recommendation_after")
            if isinstance(before, str) and isinstance(after, str):
                recommendation_changed = (
                    recommendation_changed
                    or before.strip().casefold() != after.strip().casefold()
                )
            recommendation_change_count += int(recommendation_changed)

    return {
        "debate_evidence_item_count": evidence_count,
        "debate_new_evidence_count": new_evidence_count,
        "debate_self_reported_new_evidence_count": (
            self_reported_new_evidence_count
        ),
        "debate_score_change_count": score_change_count,
        "debate_recommendation_change_count": recommendation_change_count,
        "debate_parsed_turn_count": parsed_turn_count,
        "debate_unparsed_turn_count": unparsed_turn_count,
    }


def evaluate_baselines(
    examples: Sequence[TrainingExample],
    executor: AgentExecutor,
    evaluator: QualityEvaluator,
    plans: Sequence[ExecutionPlan],
) -> List[Baseline]:
    if len(examples) != len(plans):
        raise ValueError(
            "examples and plans must have equal lengths."
        )

    baselines = []

    for example, plan in zip(examples, plans):
        source = example.source or source_from_task(example.task)
        translations = translate_independently(source, count=3)
        judge_task = build_judge_task(source, translations)
        probe_result = executor.probe(
            judge_task
        )

        no_debate_editor_output = run_editor(
            source=source,
            translations=translations,
            judge_outputs=result_outputs(probe_result),
            temperature=0.0,
        )
        no_debate_quality = float(
            evaluator(example, no_debate_editor_output)
        )

        result = executor.continue_from_probe(
            task=judge_task,
            probe_result=probe_result,
            plan=plan,
        )
        editor_output = run_editor(
            source=source,
            translations=translations,
            judge_outputs=result_outputs(result),
            temperature=0.0,
        )

        baselines.append(
            Baseline(
                quality=float(
                    evaluator(
                        example,
                        editor_output,
                    )
                ),
                cost=max(
                    float(result.total_weighted_cost),
                    1e-8,
                ),
                probe_result=probe_result,
                raw_tokens=result.total_raw_tokens,
                model_calls=result_model_calls(result),
                source=source,
                translations=translations,
                judge_task=judge_task,
                judge_outputs=result_judge_outputs(result),
                editor_output=editor_output,
                no_debate_quality=no_debate_quality,
                no_debate_editor_output=no_debate_editor_output,
            )
        )

    return baselines


class PruneTrainer:
    def __init__(
        self,
        policy: AgentPrunePolicy,
        executor: AgentExecutor,
        evaluator: QualityEvaluator,
        learning_rate: float = 1e-3,
        cost_weight: float = 0.20,
        quality_penalty: float = 4.0,
        minimum_quality_retention: float = 0.90,
        entropy_weight: float = 0.01,
        gradient_clip_norm: float = 1.0,
        metrics_path: Optional[str] = None,
    ):
        self.policy = policy
        self.executor = executor
        self.evaluator = evaluator

        self.cost_weight = cost_weight
        self.quality_penalty = quality_penalty
        self.minimum_quality_retention = (
            minimum_quality_retention
        )
        self.entropy_weight = entropy_weight
        self.gradient_clip_norm = gradient_clip_norm

        self.optimizer = torch.optim.Adam(
            policy.parameters(),
            lr=learning_rate,
        )

        self.reward_baselines: Dict[int, RewardBaseline] = {}
        self.metrics_recorder = MetricsRecorder(metrics_path)

    def train(
        self,
        examples: Sequence[TrainingExample],
        epochs: int,
        samples_per_example: int = 1,
    ) -> List[EpochMetrics]:
        if not examples:
            raise ValueError(
                "At least one training example is required."
            )

        if epochs < 1:
            raise ValueError(
                "epochs must be at least one."
            )

        if samples_per_example < 1:
            raise ValueError(
                "samples_per_example must be at least one."
            )

        self.reward_baselines = {
            index: RewardBaseline()
            for index in range(len(examples))
        }

        full_plans = [
            ExecutionPlan()
            for _ in examples
        ]

        baselines = evaluate_baselines(
            examples=examples,
            executor=self.executor,
            evaluator=self.evaluator,
            plans=full_plans,
        )

        history = []

        for epoch in range(1, epochs + 1):
            epoch_rollouts: List[RolloutMetrics] = []

            self.policy.train()

            for example_index, (
                example,
                baseline,
            ) in enumerate(
                zip(examples, baselines)
            ):
                probe_outputs = result_outputs(
                    baseline.probe_result
                )

                for sample_index in range(samples_per_example):
                    sample = self.policy.sample_plan(
                        agent_outputs=probe_outputs,
                        node_executions=(
                            baseline
                            .probe_result
                            .node_executions
                        ),
                        deterministic=False,
                    )

                    result = (
                        self.executor
                        .continue_from_probe(
                            task=baseline.judge_task,
                            probe_result=(
                                baseline.probe_result
                            ),
                            plan=sample.plan,
                        )
                    )

                    judge_outputs = result_judge_outputs(result)
                    editor_output = run_editor(
                        source=baseline.source,
                        translations=baseline.translations,
                        judge_outputs=result_outputs(result),
                        temperature=0.0,
                    )
                    quality = float(
                        self.evaluator(
                            example,
                            editor_output,
                        )
                    )
                    debate_metrics = analyze_debate_outputs(
                        judge_outputs
                    )

                    cost_ratio = (
                        result.total_weighted_cost
                        / baseline.cost
                    )

                    target_quality = (
                        baseline.quality
                        * self.minimum_quality_retention
                    )

                    quality_violation = max(
                        0.0,
                        target_quality - quality,
                    )

                    # No retained-edge or topology term.
                    reward = (
                        quality
                        - self.cost_weight * cost_ratio
                        - self.quality_penalty
                        * quality_violation
                    )

                    advantage = (
                        self.reward_baselines[
                            example_index
                        ].advantage(reward)
                    )

                    # There may be no high-similarity pairs for a
                    # sample. In that case there is no pruning action
                    # and therefore no policy gradient update.
                    policy_updated = bool(sample.log_probability.requires_grad)

                    if policy_updated:
                        loss = (
                            -advantage
                            * sample.log_probability
                            - self.entropy_weight
                            * sample.entropy
                        )

                        self.optimizer.zero_grad()
                        loss.backward()

                        torch.nn.utils.clip_grad_norm_(
                            self.policy.parameters(),
                            self.gradient_clip_norm,
                        )

                        self.optimizer.step()

                    raw_tokens = result.total_raw_tokens
                    model_calls = result_model_calls(result)

                    removed_node_ids = list(sample.plan.pruned_nodes)

                    actions = action_counts(sample)

                    candidate_pair_count = len(sample.plan.redundancy_pair_similarities)

                    rollout = RolloutMetrics(
                        stage="prune",
                        epoch=epoch,
                        example_index=example_index,
                        sample_index=sample_index,
                        quality=quality,
                        baseline_quality=baseline.quality,
                        quality_retention=safe_ratio(
                            quality,
                            baseline.quality,
                        ),
                        quality_violation=(
                            quality_violation
                        ),
                        weighted_cost=float(
                            result.total_weighted_cost
                        ),
                        baseline_weighted_cost=(
                            baseline.cost
                        ),
                        cost_ratio=cost_ratio,
                        raw_tokens=raw_tokens,
                        baseline_raw_tokens=(
                            baseline.raw_tokens
                        ),
                        raw_token_ratio=safe_ratio(
                            raw_tokens,
                            baseline.raw_tokens,
                        ),
                        model_calls=model_calls,
                        baseline_model_calls=(
                            baseline.model_calls
                        ),
                        model_calls_saved=(
                            baseline.model_calls
                            - model_calls
                            if (
                                baseline.model_calls
                                is not None
                                and model_calls is not None
                            )
                            else None
                        ),
                        reward=reward,
                        advantage=advantage,
                        entropy=float(
                            sample.entropy.detach().cpu()
                        ),
                        policy_updated=policy_updated,
                        empty_final_output=(
                            not editor_output.strip()
                        ),
                        large_quality_regression=(
                            quality < target_quality
                        ),
                        candidate_pair_count=(
                            candidate_pair_count
                        ),
                        nodes_pruned=(
                            len(removed_node_ids)
                            if removed_node_ids is not None
                            else None
                        ),
                        keep_both_count=(
                            actions["keep_both"]
                        ),
                        remove_left_count=(
                            actions["remove_left"]
                        ),
                        remove_right_count=(
                            actions["remove_right"]
                        ),
                        removed_node_ids=(
                            removed_node_ids or []
                        ),
                        judge_outputs=judge_outputs,
                        baseline_judge_outputs=(
                            baseline.judge_outputs
                        ),
                        editor_output=editor_output,
                        baseline_editor_output=baseline.editor_output,
                        no_debate_editor_output=(
                            baseline.no_debate_editor_output
                        ),
                        blind_rating=quality,
                        no_debate_blind_rating=(
                            baseline.no_debate_quality
                        ),
                        debate_blind_rating_delta=(
                            quality - baseline.no_debate_quality
                        ),
                        baseline_debate_blind_rating_delta=(
                            baseline.quality - baseline.no_debate_quality
                        ),
                        **debate_metrics,
                    )

                    epoch_rollouts.append(rollout)

                    self.metrics_recorder.write(
                        "rollout",
                        rollout,
                    )

            metrics = summarize_epoch(
                epoch=epoch,
                rollouts=epoch_rollouts,
            )

            history.append(metrics)

            self.metrics_recorder.write(
                "epoch",
                {
                    "stage": "prune",
                    **asdict(metrics),
                },
            )

            self._print_metrics("Prune", metrics)

        return history

    @staticmethod
    def _print_metrics(
        stage: str,
        metrics: EpochMetrics,
    ) -> None:
        def formatted(
            value: Optional[float],
        ) -> str:
            return (
                f"{value:.4f}"
                if value is not None
                else "n/a"
            )

        fields = [
            f"[{stage}]",
            f"epoch={metrics.epoch:03d}",
            f"quality={metrics.average_quality:.4f}",
            (
                "retention="
                f"{formatted(metrics.aggregate_quality_retention)}"
            ),
            (
                "macro_retention="
                f"{formatted(metrics.average_quality_retention)}"
            ),
            (
                "min_retention="
                f"{formatted(metrics.minimum_quality_retention)}"
            ),
            (
                "p10_retention="
                f"{formatted(metrics.p10_quality_retention)}"
            ),
            (
                "pass_rate="
                f"{formatted(metrics.quality_constraint_pass_rate)}"
            ),
            (
                "cost_ratio="
                f"{metrics.average_cost_ratio:.4f}"
            ),
            (
                "passing_cost_ratio="
                f"{formatted(metrics.average_passing_cost_ratio)}"
            ),
            f"reward={metrics.average_reward:.4f}",
            f"entropy={metrics.average_entropy:.4f}",
        ]

        if stage.lower() == "prune":
            fields.extend(
                [
                    (
                        "pruning_rate="
                        f"{formatted(metrics.pruning_rate)}"
                    ),
                    (
                        "nodes_pruned="
                        f"{formatted(metrics.average_nodes_pruned)}"
                    ),
                ]
            )

        if stage.lower() == "quant":
            fields.extend(
                [
                    (
                        "nodes_quantized="
                        f"{formatted(metrics.average_nodes_quantized)}"
                    ),
                ]
            )

        fields.extend(
            [
                (
                    "debate_rating_delta="
                    f"{formatted(metrics.average_debate_blind_rating_delta)}"
                ),
                (
                    "debate_rating_win_rate="
                    f"{formatted(metrics.debate_blind_win_rate)}"
                ),
                (
                    "baseline_debate_rating_delta="
                    f"{formatted(metrics.average_baseline_debate_blind_rating_delta)}"
                ),
                (
                    "new_evidence/rollout="
                    f"{formatted(metrics.average_debate_new_evidence)}"
                ),
                (
                    "recommendation_changes/rollout="
                    f"{formatted(metrics.average_debate_recommendation_changes)}"
                ),
                (
                    "structured_turn_rate="
                    f"{formatted(metrics.debate_structured_turn_rate)}"
                ),
                (
                    "update_rate="
                    f"{metrics.policy_update_rate:.4f}"
                ),
                f"empty={metrics.empty_output_count}",
                (
                    "regressions="
                    f"{metrics.large_quality_regression_count}"
                ),
            ]
        )

        print(" ".join(fields))


class QuantTrainer:
    def __init__(
        self,
        prune_policy: AgentPrunePolicy,
        quant_policy: AgentQuantPolicy,
        executor: AgentExecutor,
        evaluator: QualityEvaluator,
        learning_rate: float = 1e-3,
        cost_weight: float = 0.20,
        quality_penalty: float = 4.0,
        minimum_quality_retention: float = 0.90,
        entropy_weight: float = 0.01,
        gradient_clip_norm: float = 1.0,
        metrics_path: Optional[str] = None,
    ):
        self.prune_policy = prune_policy
        self.quant_policy = quant_policy
        self.executor = executor
        self.evaluator = evaluator

        self.cost_weight = cost_weight
        self.quality_penalty = quality_penalty
        self.minimum_quality_retention = (
            minimum_quality_retention
        )
        self.entropy_weight = entropy_weight
        self.gradient_clip_norm = gradient_clip_norm

        self.optimizer = torch.optim.Adam(
            quant_policy.parameters(),
            lr=learning_rate,
        )

        self.reward_baselines: Dict[int, RewardBaseline] = {}
        self.metrics_recorder = MetricsRecorder(
            metrics_path
        )

    def train(
        self,
        examples: Sequence[TrainingExample],
        epochs: int,
        samples_per_example: int = 1,
    ) -> List[EpochMetrics]:
        if not examples:
            raise ValueError(
                "At least one training example is required."
            )

        if epochs < 1:
            raise ValueError(
                "epochs must be at least one."
            )

        if samples_per_example < 1:
            raise ValueError(
                "samples_per_example must be at least one."
            )

        self.reward_baselines = {
            index: RewardBaseline()
            for index in range(len(examples))
        }

        self.prune_policy.eval()

        probe_results: List[ExecutionResult] = []
        prune_plans: List[ExecutionPlan] = []
        baselines: List[Baseline] = []
        workflow_inputs: List[Dict[str, Any]] = []

        with torch.no_grad():
            for example in examples:
                source = example.source or source_from_task(example.task)
                translations = translate_independently(source, count=3)
                judge_task = build_judge_task(source, translations)
                probe_result = self.executor.probe(
                    judge_task
                )

                prune_sample = (
                    self.prune_policy.sample_plan(
                        agent_outputs=result_outputs(
                            probe_result
                        ),
                        node_executions=(
                            probe_result.node_executions
                        ),
                        deterministic=True,
                    )
                )
                prune_plan = prune_sample.plan

                no_debate_editor_output = run_editor(
                    source=source,
                    translations=translations,
                    judge_outputs=result_outputs(probe_result),
                    temperature=0.0,
                )
                no_debate_quality = float(
                    self.evaluator(example, no_debate_editor_output)
                )

                baseline_result = (
                    self.executor.continue_from_probe(
                        task=judge_task,
                        probe_result=probe_result,
                        plan=prune_plan,
                    )
                )
                editor_output = run_editor(
                    source=source,
                    translations=translations,
                    judge_outputs=result_outputs(baseline_result),
                    temperature=0.0,
                )

                probe_results.append(probe_result)
                prune_plans.append(prune_plan)
                workflow_inputs.append(
                    {
                        "source": source,
                        "translations": translations,
                        "judge_task": judge_task,
                    }
                )
                baselines.append(
                    Baseline(
                        quality=float(
                            self.evaluator(
                                example,
                                editor_output,
                            )
                        ),
                        cost=max(
                            float(
                                baseline_result
                                .total_weighted_cost
                            ),
                            1e-8,
                        ),
                        probe_result=probe_result,
                        raw_tokens=baseline_result.total_raw_tokens,
                        model_calls=result_model_calls(
                            baseline_result
                        ),
                        source=source,
                        translations=translations,
                        judge_task=judge_task,
                        judge_outputs=result_judge_outputs(
                            baseline_result
                        ),
                        editor_output=editor_output,
                        no_debate_quality=no_debate_quality,
                        no_debate_editor_output=no_debate_editor_output,
                    )
                )

        print("Fixed-pruning baseline evaluation complete.")

        history: List[EpochMetrics] = []

        for epoch in range(1, epochs + 1):
            epoch_rollouts: List[RolloutMetrics] = []

            self.quant_policy.train()

            for example_index, (
                example,
                probe_result,
                prune_plan,
                baseline,
                workflow_input,
            ) in enumerate(
                zip(
                    examples,
                    probe_results,
                    prune_plans,
                    baselines,
                    workflow_inputs,
                )
            ):
                probe_outputs = result_outputs(
                    probe_result
                )

                for sample_index in range(
                    samples_per_example
                ):
                    sample = (
                        self.quant_policy.sample_plan(
                            agent_outputs=probe_outputs,
                            node_executions=(
                                probe_result.node_executions
                            ),
                            base_plan=prune_plan,
                            deterministic=False,
                        )
                    )

                    result = (
                        self.executor.continue_from_probe(
                            task=workflow_input["judge_task"],
                            probe_result=probe_result,
                            plan=sample.plan,
                        )
                    )

                    judge_outputs = result_judge_outputs(result)
                    editor_output = run_editor(
                        source=workflow_input["source"],
                        translations=workflow_input["translations"],
                        judge_outputs=result_outputs(result),
                        temperature=0.0,
                    )
                    quality = float(
                        self.evaluator(
                            example,
                            editor_output,
                        )
                    )
                    debate_metrics = analyze_debate_outputs(
                        judge_outputs
                    )

                    weighted_cost = float(
                        result.total_weighted_cost
                    )
                    cost_ratio = (
                        weighted_cost / baseline.cost
                    )

                    target_quality = (
                        baseline.quality
                        * self.minimum_quality_retention
                    )
                    quality_violation = max(
                        0.0,
                        target_quality - quality,
                    )

                    reward = (
                        quality
                        - self.cost_weight * cost_ratio
                        - self.quality_penalty
                        * quality_violation
                    )

                    advantage = (
                        self.reward_baselines[
                            example_index
                        ].advantage(reward)
                    )

                    policy_updated = bool(
                        sample.log_probability.requires_grad
                    )

                    if policy_updated:
                        loss = (
                            -advantage
                            * sample.log_probability
                            - self.entropy_weight
                            * sample.entropy
                        )

                        self.optimizer.zero_grad()
                        loss.backward()

                        torch.nn.utils.clip_grad_norm_(
                            self.quant_policy.parameters(),
                            self.gradient_clip_norm,
                        )

                        self.optimizer.step()

                    raw_tokens = result.total_raw_tokens
                    model_calls = result_model_calls(result)

                    rollout = RolloutMetrics(
                        stage="quant",
                        epoch=epoch,
                        example_index=example_index,
                        sample_index=sample_index,

                        quality=quality,
                        baseline_quality=baseline.quality,
                        quality_retention=safe_ratio(
                            quality,
                            baseline.quality,
                        ),
                        quality_violation=quality_violation,

                        weighted_cost=weighted_cost,
                        baseline_weighted_cost=baseline.cost,
                        cost_ratio=cost_ratio,

                        raw_tokens=raw_tokens,
                        baseline_raw_tokens=(
                            baseline.raw_tokens
                        ),
                        raw_token_ratio=safe_ratio(
                            raw_tokens,
                            baseline.raw_tokens,
                        ),

                        model_calls=model_calls,
                        baseline_model_calls=(
                            baseline.model_calls
                        ),
                        model_calls_saved=(
                            baseline.model_calls
                            - model_calls
                            if (
                                baseline.model_calls
                                is not None
                                and model_calls is not None
                            )
                            else None
                        ),

                        reward=reward,
                        advantage=advantage,
                        entropy=float(
                            sample.entropy.detach().cpu()
                        ),

                        policy_updated=policy_updated,
                        empty_final_output=(
                            not editor_output.strip()
                        ),
                        large_quality_regression=(
                            quality < target_quality
                        ),

                        nodes_quantized=len(sample.plan.quantized_nodes),
                        quantized_node_ids=list(sample.plan.quantized_nodes),
                        judge_outputs=result_judge_outputs(result),
                        baseline_judge_outputs=(
                            baseline.judge_outputs
                        ),
                        editor_output=editor_output,
                        baseline_editor_output=baseline.editor_output,
                        no_debate_editor_output=(
                            baseline.no_debate_editor_output
                        ),
                        blind_rating=quality,
                        no_debate_blind_rating=(
                            baseline.no_debate_quality
                        ),
                        debate_blind_rating_delta=(
                            quality - baseline.no_debate_quality
                        ),
                        baseline_debate_blind_rating_delta=(
                            baseline.quality - baseline.no_debate_quality
                        ),
                        **debate_metrics,
                    )

                    epoch_rollouts.append(rollout)

                    self.metrics_recorder.write(
                        "rollout",
                        rollout,
                    )

            metrics = summarize_epoch(
                epoch=epoch,
                rollouts=epoch_rollouts,
            )

            history.append(metrics)

            self.metrics_recorder.write(
                "epoch",
                {
                    "stage": "quant",
                    **asdict(metrics),
                },
            )

            PruneTrainer._print_metrics(
                "Quant",
                metrics,
            )

        return history
