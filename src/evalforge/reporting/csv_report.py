import csv
import io
import json

from evalforge.storage.models import BenchmarkRun

CSV_COLUMNS = [
    "run_id",
    "model",
    "dataset_path",
    "dataset_hash",
    "started_at",
    "completed_at",
    "run_duration_seconds",
    "example_id",
    "prompt",
    "expected_answer",
    "expected_facts",
    "responses",
    "exact_match",
    "token_f1",
    "fact_coverage",
    "average_wall_time_seconds",
    "average_generation_time_seconds",
    "average_prompt_tokens",
    "average_completion_tokens",
    "average_tokens_per_second",
    "metadata",
]


def render_csv_report(run: BenchmarkRun) -> str:
    """Serialize a persisted benchmark as one CSV row per example."""

    output = io.StringIO(newline="")
    writer = csv.DictWriter(
        output,
        fieldnames=CSV_COLUMNS,
        extrasaction="ignore",
    )
    writer.writeheader()

    for example in run.examples:
        metadata = example.metadata_json or {}
        expected_facts = metadata.get("expected_facts", [])

        writer.writerow(
            {
                "run_id": run.run_id,
                "model": run.model,
                "dataset_path": run.dataset_path,
                "dataset_hash": run.dataset_hash,
                "started_at": run.started_at.isoformat(),
                "completed_at": run.completed_at.isoformat(),
                "run_duration_seconds": run.duration_seconds,
                "example_id": example.example_id,
                "prompt": example.prompt,
                "expected_answer": example.expected_answer,
                "expected_facts": json.dumps(expected_facts, ensure_ascii=False),
                "responses": json.dumps(example.responses, ensure_ascii=False),
                "exact_match": example.exact_match,
                "token_f1": example.token_f1,
                "fact_coverage": example.fact_coverage,
                "average_wall_time_seconds": example.average_wall_time_seconds,
                "average_generation_time_seconds": (example.average_generation_time_seconds),
                "average_prompt_tokens": example.average_prompt_tokens,
                "average_completion_tokens": example.average_completion_tokens,
                "average_tokens_per_second": example.average_tokens_per_second,
                "metadata": json.dumps(
                    {key: value for key, value in metadata.items() if key != "expected_facts"},
                    ensure_ascii=False,
                ),
            }
        )

    return output.getvalue()
