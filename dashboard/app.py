"""EvalForge interactive benchmark dashboard."""

from __future__ import annotations

import os
from typing import Any

import httpx
import pandas as pd
import plotly.express as px
import streamlit as st

API_BASE_URL = os.getenv(
    "EVALFORGE_API_URL",
    "http://127.0.0.1:8000",
).rstrip("/")
API_TIMEOUT = 30.0
BENCHMARK_TIMEOUT = 900.0
DEFAULT_DATASET = "data/datasets/sample_knowledge.jsonl"


def api_get(path: str) -> Any:
    """Fetch JSON data from the EvalForge API."""
    with httpx.Client(timeout=API_TIMEOUT) as client:
        response = client.get(f"{API_BASE_URL}{path}")
        response.raise_for_status()
        return response.json()


def api_post(path: str, payload: dict[str, Any]) -> Any:
    """Submit a benchmark request to the EvalForge API."""
    with httpx.Client(timeout=BENCHMARK_TIMEOUT) as client:
        response = client.post(f"{API_BASE_URL}{path}", json=payload)
        response.raise_for_status()
        return response.json()


def api_download(path: str) -> bytes:
    """Download a report from the EvalForge API."""
    with httpx.Client(timeout=API_TIMEOUT) as client:
        response = client.get(f"{API_BASE_URL}{path}")
        response.raise_for_status()
        return response.content


def normalize_runs(payload: Any) -> list[dict[str, Any]]:
    """Normalize supported benchmark-list response formats."""
    if isinstance(payload, list):
        return payload

    if isinstance(payload, dict):
        for key in ("items", "runs", "results"):
            if isinstance(payload.get(key), list):
                return payload[key]

    return []


def metric_value(summary: dict[str, Any], key: str) -> str:
    """Format a numeric summary metric."""
    value = summary.get(key)
    if value is None:
        return "N/A"

    try:
        return f"{float(value):.2f}"
    except (TypeError, ValueError):
        return "N/A"


def percentage(value: Any) -> str:
    """Format a score between zero and one as a percentage."""
    if value is None:
        return "N/A"

    try:
        return f"{float(value) * 100:.1f}%"
    except (TypeError, ValueError):
        return "N/A"


def run_label(run: dict[str, Any]) -> str:
    """Create a readable benchmark selector label."""
    run_id = str(run.get("run_id", "Unknown"))
    model = str(run.get("model", "Unknown model"))
    started = str(run.get("started_at", "Unknown date"))
    return f"{model} | {started[:19]} | {run_id[:8]}"


def build_run_dataframe(runs: list[dict[str, Any]]) -> pd.DataFrame:
    """Create a dataframe for benchmark history charts."""
    rows = []

    for run in runs:
        summary = run.get("summary") or {}
        rows.append(
            {
                "run_id": run.get("run_id", ""),
                "model": run.get("model", "Unknown"),
                "started_at": run.get("started_at"),
                "total_examples": run.get("total_examples", 0),
                "fact_coverage": summary.get("fact_coverage"),
                "token_f1": summary.get("token_f1"),
                "exact_match": summary.get("exact_match"),
                "average_wall_time_seconds": summary.get("average_wall_time_seconds"),
                "average_tokens_per_second": summary.get("average_tokens_per_second"),
            }
        )

    return pd.DataFrame(rows)


def render_benchmark_form() -> None:
    """Render controls for launching a new benchmark."""
    st.subheader("Run a new benchmark")
    st.write("Configure an evaluation run and submit it to the EvalForge API.")

    with st.form("benchmark_execution_form"):
        dataset_path = st.text_input(
            "Dataset path",
            value=DEFAULT_DATASET,
            help="Path to a JSONL dataset, relative to the project root.",
        )
        model = st.text_input(
            "Ollama model",
            value="qwen3:4b-instruct",
            help="Enter an installed Ollama model name.",
        )

        col1, col2 = st.columns(2)
        temperature = col1.number_input(
            "Temperature",
            min_value=0.0,
            max_value=2.0,
            value=0.0,
            step=0.1,
        )
        max_tokens = col2.number_input(
            "Maximum tokens",
            min_value=1,
            max_value=8192,
            value=512,
            step=128,
        )

        col3, col4 = st.columns(2)
        repeat_count = col3.number_input(
            "Repeat count",
            min_value=1,
            max_value=20,
            value=3,
            step=1,
        )
        warmup_count = col4.number_input(
            "Warmup count",
            min_value=0,
            max_value=10,
            value=1,
            step=1,
        )

        submitted = st.form_submit_button(
            "Run Benchmark",
            type="primary",
            width="stretch",
        )

    if submitted:
        if not dataset_path.strip():
            st.error("Enter a dataset path.")
            return
        if not model.strip():
            st.error("Enter an Ollama model name.")
            return

        payload = {
            "dataset_path": dataset_path.strip(),
            "model": model.strip(),
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
            "repeat_count": int(repeat_count),
            "warmup_count": int(warmup_count),
        }

        with st.spinner("Running benchmark. This may take several minutes..."):
            try:
                result = api_post("/api/v1/benchmarks", payload)
            except httpx.HTTPStatusError as exc:
                st.error(f"Benchmark request failed: HTTP {exc.response.status_code}")
                try:
                    st.code(exc.response.json())
                except ValueError:
                    st.code(exc.response.text)
                return
            except httpx.HTTPError as exc:
                st.error(f"Could not complete benchmark request: {exc}")
                return

        st.success("Benchmark completed successfully!")
        run_id = result.get("run_id")

        if run_id:
            st.write(f"**Run ID:** `{run_id}`")

        summary = result.get("summary")
        if isinstance(summary, dict):
            col1, col2, col3 = st.columns(3)
            col1.metric("Fact coverage", percentage(summary.get("fact_coverage")))
            col2.metric("Token F1", percentage(summary.get("token_f1")))
            col3.metric(
                "Average latency",
                f"{metric_value(summary, 'average_wall_time_seconds')}s",
            )

        if run_id:
            st.session_state["latest_run_id"] = run_id
            st.success("Refreshing benchmark history...")
            st.rerun()
        else:
            st.warning("The API completed the request but did not return a run ID.")


def render_overview(runs: list[dict[str, Any]]) -> None:
    """Render dashboard-wide benchmark statistics."""
    st.subheader("Benchmark overview")

    total_runs = len(runs)
    total_examples = sum(int(run.get("total_examples") or 0) for run in runs)

    coverage_values = [
        float(run["summary"]["fact_coverage"])
        for run in runs
        if run.get("summary", {}).get("fact_coverage") is not None
    ]
    latency_values = [
        float(run["summary"]["average_wall_time_seconds"])
        for run in runs
        if run.get("summary", {}).get("average_wall_time_seconds") is not None
    ]

    average_coverage = sum(coverage_values) / len(coverage_values) if coverage_values else None
    average_latency = sum(latency_values) / len(latency_values) if latency_values else None

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Benchmark runs", total_runs)
    col2.metric("Examples evaluated", total_examples)
    col3.metric("Average fact coverage", percentage(average_coverage))
    col4.metric(
        "Average latency",
        f"{average_latency:.2f}s" if average_latency is not None else "N/A",
    )


def render_history(runs: list[dict[str, Any]]) -> None:
    """Render benchmark history and charts."""
    st.subheader("Benchmark history")

    if not runs:
        st.info("No benchmark runs are available yet.")
        return

    dataframe = build_run_dataframe(runs)
    display_columns = [
        "model",
        "started_at",
        "total_examples",
        "fact_coverage",
        "token_f1",
        "exact_match",
        "average_wall_time_seconds",
        "average_tokens_per_second",
    ]

    st.dataframe(
        dataframe[display_columns],
        width="stretch",
        hide_index=True,
    )

    chart_data = dataframe.dropna(subset=["fact_coverage", "model"])
    if not chart_data.empty:
        st.markdown("#### Fact coverage by benchmark run")
        chart = px.bar(
            chart_data,
            x="run_id",
            y="fact_coverage",
            color="model",
            hover_data=["started_at", "total_examples"],
            labels={
                "run_id": "Benchmark run",
                "fact_coverage": "Fact coverage",
                "model": "Model",
            },
            title="Fact coverage comparison",
        )
        chart.update_yaxes(range=[0, 1])
        st.plotly_chart(chart, width="stretch")

    latency_data = dataframe.dropna(subset=["average_wall_time_seconds"])
    if not latency_data.empty:
        st.markdown("#### Average response latency")
        chart = px.bar(
            latency_data,
            x="run_id",
            y="average_wall_time_seconds",
            color="model",
            hover_data=["started_at", "total_examples"],
            labels={
                "run_id": "Benchmark run",
                "average_wall_time_seconds": "Latency (seconds)",
                "model": "Model",
            },
            title="Average wall-clock latency",
        )
        st.plotly_chart(chart, width="stretch")


def render_comparison(runs: list[dict[str, Any]]) -> None:
    """Compare two persisted benchmark runs."""
    st.subheader("Compare benchmark runs")
    st.write("Select two runs to compare model quality, response latency, and throughput.")

    if len(runs) < 2:
        st.info("At least two benchmark runs are required for comparison.")
        return

    run_options = {run_label(run): run for run in runs}
    labels = list(run_options)

    col1, col2 = st.columns(2)
    first_label = col1.selectbox(
        "Baseline run",
        options=labels,
        index=1 if len(labels) > 1 else 0,
        key="comparison_baseline",
    )
    second_label = col2.selectbox(
        "Comparison run",
        options=labels,
        index=0,
        key="comparison_candidate",
    )

    baseline = run_options[first_label]
    candidate = run_options[second_label]

    if baseline.get("run_id") == candidate.get("run_id"):
        st.warning("Select two different benchmark runs.")
        return

    try:
        baseline_detail = api_get(f"/api/v1/benchmarks/{baseline['run_id']}")
        candidate_detail = api_get(f"/api/v1/benchmarks/{candidate['run_id']}")
    except (httpx.HTTPError, KeyError) as exc:
        st.error(f"Could not load both benchmark runs: {exc}")
        return

    baseline_summary = baseline_detail.get("summary") or {}
    candidate_summary = candidate_detail.get("summary") or {}

    metrics = [
        ("Exact match", "exact_match", True, True),
        ("Token F1", "token_f1", True, True),
        ("Fact coverage", "fact_coverage", True, True),
        ("Average latency (s)", "average_wall_time_seconds", False, False),
        ("Median latency (s)", "median_wall_time_seconds", False, False),
        ("P95 latency (s)", "p95_wall_time_seconds", False, False),
        ("Tokens per second", "average_tokens_per_second", True, False),
    ]

    st.markdown("#### Side-by-side results")

    comparison_rows = []
    for label, key, higher_is_better, is_percentage in metrics:
        baseline_value = baseline_summary.get(key)
        candidate_value = candidate_summary.get(key)

        comparison_rows.append(
            {
                "Metric": label,
                "Baseline": (
                    percentage(baseline_value)
                    if is_percentage
                    else metric_value(baseline_summary, key)
                ),
                "Comparison": (
                    percentage(candidate_value)
                    if is_percentage
                    else metric_value(candidate_summary, key)
                ),
                "Difference": (
                    f"{(float(candidate_value) - float(baseline_value)) * 100:+.1f} pp"
                    if is_percentage and baseline_value is not None and candidate_value is not None
                    else (
                        f"{float(candidate_value) - float(baseline_value):+.2f}"
                        if baseline_value is not None and candidate_value is not None
                        else "N/A"
                    )
                ),
                "Better result": (
                    "Comparison"
                    if candidate_value is not None
                    and baseline_value is not None
                    and (
                        (float(candidate_value) > float(baseline_value))
                        if higher_is_better
                        else (float(candidate_value) < float(baseline_value))
                    )
                    else (
                        "Baseline"
                        if candidate_value is not None
                        and baseline_value is not None
                        and float(candidate_value) != float(baseline_value)
                        else "Tie / N/A"
                    ),
                ),
            }
        )

    st.dataframe(
        pd.DataFrame(comparison_rows),
        width="stretch",
        hide_index=True,
    )

    st.markdown("#### Quality comparison")

    quality_rows = []
    for label, key in [
        ("Exact match", "exact_match"),
        ("Token F1", "token_f1"),
        ("Fact coverage", "fact_coverage"),
    ]:
        quality_rows.extend(
            [
                {
                    "Metric": label,
                    "Run": "Baseline",
                    "Score": baseline_summary.get(key),
                },
                {
                    "Metric": label,
                    "Run": "Comparison",
                    "Score": candidate_summary.get(key),
                },
            ]
        )

    quality_data = pd.DataFrame(quality_rows).dropna(subset=["Score"])
    if not quality_data.empty:
        chart = px.bar(
            quality_data,
            x="Metric",
            y="Score",
            color="Run",
            barmode="group",
            range_y=[0, 1],
            title="Quality metric comparison",
        )
        st.plotly_chart(chart, width="stretch")

    st.markdown("#### Performance comparison")

    performance_rows = []
    for label, key in [
        ("Average latency", "average_wall_time_seconds"),
        ("Median latency", "median_wall_time_seconds"),
        ("P95 latency", "p95_wall_time_seconds"),
    ]:
        for run_name, summary in [
            ("Baseline", baseline_summary),
            ("Comparison", candidate_summary),
        ]:
            value = summary.get(key)
            if value is not None:
                performance_rows.append({"Metric": label, "Run": run_name, "Seconds": float(value)})

    performance_data = pd.DataFrame(performance_rows)
    if not performance_data.empty:
        chart = px.bar(
            performance_data,
            x="Metric",
            y="Seconds",
            color="Run",
            barmode="group",
            title="Latency comparison (lower is better)",
        )
        st.plotly_chart(chart, width="stretch")

    st.markdown("#### Run metadata")
    metadata = pd.DataFrame(
        [
            {
                "Run": "Baseline",
                "Model": baseline_detail.get("model", "N/A"),
                "Examples": baseline_detail.get("total_examples", "N/A"),
                "Dataset hash": baseline_detail.get("dataset_hash", "N/A"),
            },
            {
                "Run": "Comparison",
                "Model": candidate_detail.get("model", "N/A"),
                "Examples": candidate_detail.get("total_examples", "N/A"),
                "Dataset hash": candidate_detail.get("dataset_hash", "N/A"),
            },
        ]
    )
    st.dataframe(metadata, width="stretch", hide_index=True)

    if (
        baseline_detail.get("dataset_hash")
        and candidate_detail.get("dataset_hash")
        and baseline_detail["dataset_hash"] != candidate_detail["dataset_hash"]
    ):
        st.warning(
            "These runs used different dataset hashes. Interpret quality differences "
            "carefully because the datasets may not be directly comparable."
        )


def render_run_details(run: dict[str, Any]) -> None:
    """Render metadata, metrics, and individual example results."""
    summary = run.get("summary") or {}

    st.subheader("Selected benchmark")
    st.write(f"**Run ID:** `{run.get('run_id', 'N/A')}`")
    st.write(f"**Model:** {run.get('model', 'N/A')}")
    st.write(f"**Dataset:** `{run.get('dataset_path', 'N/A')}`")
    st.write(f"**Dataset SHA-256:** `{run.get('dataset_hash', 'N/A')}`")
    st.write(f"**Started:** {run.get('started_at', 'N/A')}")
    st.write(f"**Completed:** {run.get('completed_at', 'N/A')}")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Exact match", percentage(summary.get("exact_match")))
    col2.metric("Token F1", percentage(summary.get("token_f1")))
    col3.metric("Fact coverage", percentage(summary.get("fact_coverage")))
    col4.metric(
        "Average latency",
        f"{metric_value(summary, 'average_wall_time_seconds')}s",
    )

    col5, col6, col7, col8 = st.columns(4)
    col5.metric("Median latency", f"{metric_value(summary, 'median_wall_time_seconds')}s")
    col6.metric("P95 latency", f"{metric_value(summary, 'p95_wall_time_seconds')}s")
    col7.metric("Prompt tokens", metric_value(summary, "average_prompt_tokens"))
    col8.metric("Tokens per second", metric_value(summary, "average_tokens_per_second"))

    examples = run.get("examples", [])
    st.markdown("#### Individual evaluation results")

    if not examples:
        st.info("This benchmark has no individual example records.")
        return

    for index, example in enumerate(examples, start=1):
        example_id = example.get("example_id", f"Example {index}")

        with st.expander(f"{index}. {example_id}"):
            st.markdown("**Prompt**")
            st.write(example.get("prompt") or "Not available")

            st.markdown("**Expected answer**")
            st.write(example.get("expected_answer") or "Not provided")

            metadata = example.get("metadata_json") or example.get("metadata") or {}
            expected_facts = metadata.get("expected_facts", [])

            if expected_facts:
                st.markdown("**Expected facts**")
                for fact in expected_facts:
                    st.markdown(f"- {fact}")

            responses = example.get("responses") or []
            st.markdown("**Model responses**")

            if responses:
                for response_index, response in enumerate(responses, start=1):
                    st.markdown(f"Response {response_index}")
                    st.write(response)
            else:
                st.info("No response text was stored for this example.")

            score_col1, score_col2, score_col3 = st.columns(3)
            score_col1.metric("Exact match", percentage(example.get("exact_match")))
            score_col2.metric("Token F1", percentage(example.get("token_f1")))
            score_col3.metric("Fact coverage", percentage(example.get("fact_coverage")))

            perf_col1, perf_col2, perf_col3 = st.columns(3)
            wall_time = example.get("average_wall_time_seconds")
            generation_time = example.get("average_generation_time_seconds")
            throughput = example.get("average_tokens_per_second")

            perf_col1.metric(
                "Wall time",
                f"{float(wall_time):.2f}s" if wall_time is not None else "N/A",
            )
            perf_col2.metric(
                "Generation time",
                f"{float(generation_time):.2f}s" if generation_time is not None else "N/A",
            )
            perf_col3.metric(
                "Tokens/sec",
                f"{float(throughput):.2f}" if throughput is not None else "N/A",
            )


def render_downloads(run_id: str) -> None:
    """Render report download controls."""
    st.subheader("Download benchmark reports")

    formats = [
        ("JSON", "json", "application/json"),
        ("CSV", "csv", "text/csv"),
        ("HTML", "html", "text/html"),
    ]

    columns = st.columns(3)
    for column, (label, extension, mime_type) in zip(
        columns,
        formats,
        strict=True,
    ):
        try:
            content = api_download(f"/api/v1/benchmarks/{run_id}/reports/{extension}")
            column.download_button(
                label=f"Download {label}",
                data=content,
                file_name=f"evalforge-{run_id}.{extension}",
                mime=mime_type,
                key=f"download-{run_id}-{extension}",
                width="stretch",
            )
        except httpx.HTTPError as exc:
            column.warning(f"{label} report unavailable: {exc}")


def main() -> None:
    """Run the EvalForge Streamlit dashboard."""
    st.set_page_config(
        page_title="EvalForge Dashboard",
        page_icon="📊",
        layout="wide",
    )

    st.title("EvalForge")
    st.caption("LLM Evaluation and Benchmarking Platform")

    st.sidebar.header("Dashboard")
    st.sidebar.caption(f"API: {API_BASE_URL}")

    try:
        health = api_get("/health")
    except httpx.HTTPError as exc:
        st.error("Cannot connect to the EvalForge API.")
        st.code(str(exc))
        st.info(
            "Start the FastAPI server in another PowerShell window, then refresh this dashboard."
        )
        st.stop()

    st.sidebar.success("API connected")
    st.sidebar.caption(f"Health response: {health}")

    render_benchmark_form()
    st.divider()

    try:
        runs = normalize_runs(api_get("/api/v1/benchmarks"))
    except httpx.HTTPError as exc:
        st.error("Could not load benchmark history.")
        st.code(str(exc))
        st.stop()

    render_overview(runs)
    st.divider()
    render_history(runs)

    st.divider()
    render_comparison(runs)

    st.divider()
    st.subheader("Explore a benchmark run")

    if not runs:
        st.info("No benchmark runs are available yet. Use the form above to launch your first run.")
        return

    latest_run_id = st.session_state.pop("latest_run_id", None)
    default_index = 0

    if latest_run_id:
        for index, run in enumerate(runs):
            if run.get("run_id") == latest_run_id:
                default_index = index
                break

    selected_run = st.selectbox(
        "Select a benchmark",
        options=runs,
        index=default_index,
        format_func=run_label,
    )

    run_id = selected_run.get("run_id")
    if not run_id:
        st.error("The selected benchmark does not contain a run ID.")
        return

    try:
        detail = api_get(f"/api/v1/benchmarks/{run_id}")
    except httpx.HTTPError as exc:
        st.error("Could not load the selected benchmark details.")
        st.code(str(exc))
        return

    render_run_details(detail)
    st.divider()
    render_downloads(run_id)

    st.sidebar.divider()
    st.sidebar.caption("EvalForge | Local LLM evaluation")


if __name__ == "__main__":
    main()
