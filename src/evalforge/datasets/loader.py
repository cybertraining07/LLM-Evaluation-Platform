import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DatasetExample:
    """A single question-and-answer evaluation example."""

    id: str
    prompt: str
    expected_answer: str | None = None
    expected_facts: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


def load_jsonl(path: str | Path) -> list[DatasetExample]:
    """Load and validate evaluation examples from a JSONL file."""

    file_path = Path(path)

    if not file_path.is_file():
        raise FileNotFoundError(f"Dataset file does not exist: {file_path}")

    examples: list[DatasetExample] = []
    seen_ids: set[str] = set()

    with file_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {file_path}:{line_number}: {exc.msg}") from exc

            if not isinstance(record, dict):
                raise ValueError(f"Expected a JSON object at {file_path}:{line_number}.")

            example_id = record.get("id")
            prompt = record.get("prompt")
            expected_answer = record.get("expected_answer")
            expected_facts = record.get("expected_facts", [])
            metadata = record.get("metadata", {})

            if not isinstance(example_id, str) or not example_id.strip():
                raise ValueError(f"Missing or invalid 'id' at {file_path}:{line_number}.")

            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f"Missing or invalid 'prompt' at {file_path}:{line_number}.")

            if example_id in seen_ids:
                raise ValueError(
                    f"Duplicate example id '{example_id}' at {file_path}:{line_number}."
                )

            if expected_answer is not None and not isinstance(expected_answer, str):
                raise ValueError(f"Invalid 'expected_answer' at {file_path}:{line_number}.")

            if not isinstance(expected_facts, list) or not all(
                isinstance(fact, str) for fact in expected_facts
            ):
                raise ValueError(f"Invalid 'expected_facts' at {file_path}:{line_number}.")

            if not isinstance(metadata, dict):
                raise ValueError(f"Invalid 'metadata' at {file_path}:{line_number}.")

            seen_ids.add(example_id)

            examples.append(
                DatasetExample(
                    id=example_id,
                    prompt=prompt,
                    expected_answer=expected_answer,
                    expected_facts=tuple(expected_facts),
                    metadata=metadata,
                )
            )

    if not examples:
        raise ValueError(f"Dataset contains no examples: {file_path}")

    return examples
