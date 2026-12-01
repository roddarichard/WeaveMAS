import json
from pathlib import Path
from typing import List

from structures import TrainingExample


def load_jsonl(path: str) -> List[TrainingExample]:
    examples = []

    with Path(path).open(
        "r",
        encoding="utf-8",
    ) as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON on line {line_number}."
                ) from error

            if "task" not in record:
                raise ValueError(
                    f"Missing task on line {line_number}."
                )

            examples.append(
                TrainingExample(
                    task=record["task"],
                    source=record.get("source"),
                    reference=record.get("reference"),
                )
            )

    if not examples:
        raise ValueError(
            f"No examples were loaded from {path!r}."
        )

    return examples
