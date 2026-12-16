import json
from datetime import datetime
from typing import Any

from evalforge.storage.models import BenchmarkRun


def _datetime_value(value: datetime) -> str:
    """Return a JSON-compatible ISO timestamp."""

    return value.isoformat()


def build_json_report(run: BenchmarkRun) -> dict[str, Any]:
    """Build a complete JSON-compatible report from a persisted benchmark."""

    return {
        "report_version": "1.0",
        "run": {
            "run_id": run.run_id,
            "model": run.model,
            "dataset_path": run.dataset_path,
            "dataset_hash": run.dataset_hash,
            "started_at": _datetime_value(run.started_at),
            "completed_at": _datetime_value(run.completed_at),
            "duration_seconds": run.duration_seconds,
            "total_examples": run.total_examples,
            "created_at": _datetime_value(run.created_at),
        },
        "summary": run.summary,
        "examples": [
            {
                "example_id": example.example_id,
                "prompt": example.prompt,
                "expected_answer": example.expected_answer,
                "expected_facts": example.metadata_json.get("expected_facts", []),
                "responses": example.responses,
                "scores": {
                    "exact_match": example.exact_match,
                    "token_f1": example.token_f1,
                    "fact_coverage": example.fact_coverage,
                },
                "performance": {
                    "average_wall_time_seconds": example.average_wall_time_seconds,
                    "average_generation_time_seconds": (example.average_generation_time_seconds),
                    "average_prompt_tokens": example.average_prompt_tokens,
                    "average_completion_tokens": example.average_completion_tokens,
                    "average_tokens_per_second": example.average_tokens_per_second,
                },
                "metadata": {
                    key: value
                    for key, value in example.metadata_json.items()
                    if key != "expected_facts"
                },
            }
            for example in run.examples
        ],
    }


def render_json_report(run: BenchmarkRun) -> str:
    """Serialize a persisted benchmark as formatted JSON."""

    return json.dumps(
        build_json_report(run),
        indent=2,
        ensure_ascii=False,
    )
