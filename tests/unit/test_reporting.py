import csv
import io
import json
from datetime import UTC, datetime

from evalforge.reporting.csv_report import render_csv_report
from evalforge.reporting.html_report import render_html_report
from evalforge.reporting.json_report import build_json_report, render_json_report
from evalforge.storage.models import BenchmarkRun, ExampleResultRecord


def _make_run() -> BenchmarkRun:
    """Build a persisted-run-shaped object for report tests."""

    example = ExampleResultRecord(
        example_id="python-definition",
        prompt="What is Python?",
        expected_answer="Python is a programming language.",
        responses=["Python is a high-level programming language."],
        exact_match=0.0,
        token_f1=0.8,
        fact_coverage=1.0,
        average_wall_time_seconds=1.5,
        average_generation_time_seconds=1.2,
        average_prompt_tokens=10.0,
        average_completion_tokens=12.0,
        average_tokens_per_second=10.0,
        metadata_json={
            "category": "programming",
            "expected_facts": ["Python is a programming language."],
        },
    )

    run = BenchmarkRun(
        run_id="test-run-123",
        model="qwen3:4b-instruct",
        dataset_path="data/datasets/sample.jsonl",
        dataset_hash="a" * 64,
        started_at=datetime(2026, 12, 15, 10, 0, tzinfo=UTC),
        completed_at=datetime(2026, 12, 15, 10, 1, tzinfo=UTC),
        duration_seconds=60.0,
        total_examples=1,
        summary={
            "total_examples": 1,
            "exact_match": 0.0,
            "token_f1": 0.8,
            "fact_coverage": 1.0,
        },
        created_at=datetime(2026, 12, 15, 10, 1, tzinfo=UTC),
    )
    run.examples = [example]

    return run


def test_build_json_report_includes_run_summary_and_example() -> None:
    run = _make_run()

    report = build_json_report(run)

    assert report["report_version"] == "1.0"
    assert report["run"]["run_id"] == "test-run-123"
    assert report["summary"]["fact_coverage"] == 1.0
    assert report["examples"][0]["example_id"] == "python-definition"
    assert report["examples"][0]["expected_facts"] == ["Python is a programming language."]
    assert report["examples"][0]["metadata"] == {"category": "programming"}


def test_render_json_report_returns_valid_formatted_json() -> None:
    report = render_json_report(_make_run())

    parsed = json.loads(report)

    assert parsed["run"]["model"] == "qwen3:4b-instruct"
    assert len(parsed["examples"]) == 1


def test_render_csv_report_includes_header_and_example_row() -> None:
    report = render_csv_report(_make_run())

    rows = list(csv.DictReader(io.StringIO(report)))

    assert len(rows) == 1
    assert rows[0]["run_id"] == "test-run-123"
    assert rows[0]["example_id"] == "python-definition"
    assert rows[0]["model"] == "qwen3:4b-instruct"
    assert rows[0]["fact_coverage"] == "1.0"
    assert json.loads(rows[0]["expected_facts"]) == ["Python is a programming language."]


def test_render_csv_report_with_no_examples_returns_header_only() -> None:
    run = _make_run()
    run.examples = []

    report = render_csv_report(run)

    rows = list(csv.reader(io.StringIO(report)))

    assert len(rows) == 1
    assert "example_id" in rows[0]


def test_render_html_report_includes_benchmark_details_and_examples() -> None:
    report = render_html_report(_make_run())

    assert "<!DOCTYPE html>" in report
    assert "EvalForge Benchmark Report" in report
    assert "test-run-123" in report
    assert "qwen3:4b-instruct" in report
    assert "python-definition" in report
    assert "What is Python?" in report
    assert "Python is a programming language." in report
    assert "Aggregate metrics" in report
    assert "Individual evaluation results" in report


def test_render_html_report_escapes_untrusted_content() -> None:
    run = _make_run()
    run.examples[0].prompt = "<script>alert('unsafe')</script>"

    report = render_html_report(run)

    assert "<script>alert('unsafe')</script>" not in report
    assert "&lt;script&gt;" in report


def test_render_html_report_handles_empty_examples() -> None:
    run = _make_run()
    run.examples = []

    report = render_html_report(run)

    assert "No example results recorded." in report
