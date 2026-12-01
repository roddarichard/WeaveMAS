from __future__ import annotations

import json
import re
from collections import defaultdict
from typing import Dict, List, Protocol

from structures import TrainingExample


class QualityEvaluator(Protocol):
    def __call__(
        self,
        example: TrainingExample,
        system_output: str,
    ) -> float:
        ...


class TokenF1Evaluator:
    @staticmethod
    def _tokens(text: str) -> List[str]:
        return re.findall(r"\w+", text.lower())

    def __call__(
        self,
        example: TrainingExample,
        system_output: str,
    ) -> float:
        if example.reference is None:
            raise ValueError(
                "TokenF1Evaluator requires example.reference."
            )

        prediction = self._tokens(system_output)
        reference = self._tokens(example.reference)

        if not prediction or not reference:
            return 0.0

        prediction_counts: Dict[str, int] = defaultdict(int)
        reference_counts: Dict[str, int] = defaultdict(int)

        for token in prediction:
            prediction_counts[token] += 1

        for token in reference:
            reference_counts[token] += 1

        overlap = sum(
            min(count, reference_counts[token])
            for token, count in prediction_counts.items()
        )

        precision = overlap / len(prediction)
        recall = overlap / len(reference)

        if precision + recall == 0:
            return 0.0

        return (
            2
            * precision
            * recall
            / (precision + recall)
        )


class ChrFEvaluator:
    def __init__(self):
        from sacrebleu.metrics import CHRF

        self.metric = CHRF()

    def __call__(
        self,
        example: TrainingExample,
        system_output: str,
    ) -> float:
        if example.reference is None:
            raise ValueError(
                "ChrFEvaluator requires example.reference."
            )

        score = self.metric.sentence_score(
            system_output,
            [example.reference],
        )

        return float(score.score) / 100.0


class BleuEvaluator:
    def __init__(self):
        from sacrebleu.metrics import BLEU

        self.metric = BLEU()

    def __call__(
        self,
        example: TrainingExample,
        system_output: str,
    ) -> float:
        if example.reference is None:
            raise ValueError(
                "BleuEvaluator requires example.reference."
            )

        score = self.metric.sentence_score(
            system_output,
            [example.reference],
        )

        return float(score.score) / 100.0


class CometKiwiEvaluator:
    def __init__(
        self,
        model_name: str = "Unbabel/wmt22-cometkiwi-da",
        batch_size: int = 8,
        gpus: int = 0,
    ):
        from comet import download_model, load_from_checkpoint

        checkpoint = download_model(model_name)
        self.model = load_from_checkpoint(checkpoint)
        self.batch_size = batch_size
        self.gpus = gpus

    def __call__(
        self,
        example: TrainingExample,
        system_output: str,
    ) -> float:
        source = example.source or example.task

        prediction = self.model.predict(
            [
                {
                    "src": source,
                    "mt": system_output,
                }
            ],
            batch_size=self.batch_size,
            gpus=self.gpus,
            progress_bar=False,
        )

        if hasattr(prediction, "system_score"):
            return float(prediction.system_score)

        return float(prediction["system_score"])


class LLMJudgeEvaluator:
    """Score poetry translation quality using three rubric dimensions."""

    DIMENSIONS = (
        "beauty_of_form",
        "beauty_of_meaning",
        "beauty_of_sound",
    )

    def __init__(self, model_name: str | None = None):
        from client import (
            LLM_EVALUATOR_MODEL,
            load_prompt,
            req,
            source_from_task,
        )

        self.model_name = model_name or LLM_EVALUATOR_MODEL
        self.system_prompt = load_prompt("poetry_llm_evaluator.txt")
        self._request = req
        self._source_from_task = source_from_task

    @classmethod
    def _parse_scores(cls, response: str) -> Dict[str, int]:
        text = response.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)

        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end < start:
            raise ValueError(
                "LLM poetry evaluator did not return a JSON score object."
            )

        try:
            values = json.loads(text[start:end + 1])
        except json.JSONDecodeError as error:
            raise ValueError(
                "LLM poetry evaluator returned invalid JSON."
            ) from error

        scores: Dict[str, int] = {}
        for dimension in cls.DIMENSIONS:
            score = values.get(dimension) if isinstance(values, dict) else None
            if (
                isinstance(score, bool)
                or not isinstance(score, int)
                or not 1 <= score <= 5
            ):
                raise ValueError(
                    "LLM poetry evaluator scores must be integers from 1 to 5; "
                    f"invalid {dimension!r} score: {score!r}."
                )
            scores[dimension] = score

        return scores

    def evaluate_with_details(
        self,
        example: TrainingExample,
        system_output: str,
    ) -> tuple[float, Dict[str, int]]:
        source = example.source or self._source_from_task(example.task)
        if not source.strip():
            raise ValueError(
                "LLMJudgeEvaluator requires the Chinese source poem."
            )

        response = self._request(
            system=self.system_prompt,
            user=(
                f"Original Chinese poem:\n{source}\n\n"
                f"English translation:\n{system_output}\n\n"
                "Return the three rubric scores as JSON."
            ),
            model=self.model_name,
            temperature=0.0,
        )
        
        scores = self._parse_scores(response)

        # Map the rubric's 1–5 range to the trainer's 0–1 quality scale.
        quality = (
            sum(scores.values()) - len(self.DIMENSIONS)
        ) / (4 * len(self.DIMENSIONS))
        return quality, scores

    def __call__(
        self,
        example: TrainingExample,
        system_output: str,
    ) -> float:
        quality, _ = self.evaluate_with_details(example, system_output)
        return quality


def build_evaluator(name: str) -> QualityEvaluator:

    if name == "token-f1":
        return TokenF1Evaluator()

    if name == "chrf":
        return ChrFEvaluator()

    if name == "bleu":
        return BleuEvaluator()

    if name == "comet":
        return CometKiwiEvaluator()

    if name == "llm":
        return LLMJudgeEvaluator()

    raise ValueError(f"Unknown evaluator {name!r}.")
