from __future__ import annotations

import hashlib
import math
import re
from typing import List, Protocol, Sequence, Tuple


class EmbeddingProvider(Protocol):
    def embed(self, text: str) -> List[float]:
        ...


class HashEmbedding:
    """
    Deterministic, dependency-free feature hashing.

    Useful for tests and small experiments. SentenceTransformerEmbedding
    will generally provide better semantic features.
    """

    def __init__(self, dimensions: int = 384):
        self.dimensions = dimensions

    def _feature_index_and_sign(
        self,
        feature: str,
    ) -> Tuple[int, float]:
        digest = hashlib.sha256(
            feature.encode("utf-8")
        ).digest()

        index = int.from_bytes(
            digest[:8],
            "big",
        ) % self.dimensions

        sign = 1.0 if digest[8] % 2 == 0 else -1.0

        return index, sign

    def embed(self, text: str) -> List[float]:
        tokens = re.findall(
            r"[a-zA-Z0-9_\u4e00-\u9fff]+",
            text.lower(),
        )

        features = list(tokens)
        features.extend(
            f"{tokens[index]}::{tokens[index + 1]}"
            for index in range(len(tokens) - 1)
        )

        vector = [0.0] * self.dimensions

        for feature in features:
            index, sign = self._feature_index_and_sign(feature)
            vector[index] += sign

        norm = math.sqrt(
            sum(value * value for value in vector)
        )

        if norm == 0:
            return vector

        return [value / norm for value in vector]


class SentenceTransformerEmbedding:
    def __init__(
        self,
        model_name: str = (
            "sentence-transformers/all-MiniLM-L6-v2"
        ),
    ):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)

    def embed(self, text: str) -> List[float]:
        vector = self.model.encode(
            text,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return vector.tolist()


def cosine_similarity(
    left: Sequence[float],
    right: Sequence[float],
) -> float:
    if len(left) != len(right):
        raise ValueError("Embedding dimensions do not match.")

    numerator = sum(
        left_value * right_value
        for left_value, right_value in zip(left, right)
    )

    left_norm = math.sqrt(
        sum(value * value for value in left)
    )
    right_norm = math.sqrt(
        sum(value * value for value in right)
    )

    if left_norm == 0 or right_norm == 0:
        return 0.0

    similarity = numerator / (left_norm * right_norm)

    # Normalize cosine similarity to [0, 1].
    return max(
        0.0,
        min(1.0, (similarity + 1.0) / 2.0),
    )