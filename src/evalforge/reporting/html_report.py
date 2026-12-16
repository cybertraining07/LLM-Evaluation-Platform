"""HTML report generation for EvalForge benchmark runs."""

from html import escape

from evalforge.storage.models import BenchmarkRun


def _display(value: object) -> str:
    """Format optional values for HTML output."""
    if value is None:
        return "N/A"

    if isinstance(value, float):
        return f"{value:.4f}"

    return str(value)


def render_html_report(run: BenchmarkRun) -> str:
    """Render a complete, self-contained HTML benchmark report."""
    summary = run.summary or {}

    summary_rows = [
        ("Total examples", run.total_examples),
        ("Exact match", summary.get("exact_match")),
        ("Token F1", summary.get("token_f1")),
        ("Fact coverage", summary.get("fact_coverage")),
        (
            "Average wall time (seconds)",
            summary.get("average_wall_time_seconds"),
        ),
        (
            "Median wall time (seconds)",
            summary.get("median_wall_time_seconds"),
        ),
        (
            "P95 wall time (seconds)",
            summary.get("p95_wall_time_seconds"),
        ),
        (
            "Average tokens per second",
            summary.get("average_tokens_per_second"),
        ),
    ]

    summary_html = "\n".join(
        (f"<tr><th>{escape(str(label))}</th><td>{escape(_display(value))}</td></tr>")
        for label, value in summary_rows
    )

    example_sections = []

    for index, example in enumerate(run.examples, start=1):
        metadata = example.metadata_json or {}
        expected_facts = metadata.get("expected_facts", [])

        facts_html = "".join(f"<li>{escape(str(fact))}</li>" for fact in expected_facts)

        responses_html = "".join(
            (
                '<div class="response">'
                f"<h4>Response {response_index}</h4>"
                f"<pre>{escape(str(response))}</pre>"
                "</div>"
            )
            for response_index, response in enumerate(
                example.responses or [],
                start=1,
            )
        )

        example_sections.append(
            f"""
            <section class="example">
                <h3>{index}. {escape(example.example_id)}</h3>
                <h4>Category</h4>
                <p>{escape(str(metadata.get("category", "N/A")))}</p>
                <h4>Prompt</h4>
                <pre>{escape(example.prompt or "N/A")}</pre>
                <h4>Expected answer</h4>
                <pre>{escape(example.expected_answer or "N/A")}</pre>
                <h4>Expected facts</h4>
                <ul>{facts_html or "<li>N/A</li>"}</ul>
                <h4>Model responses</h4>
                {responses_html or "<p>No responses recorded.</p>"}
                <h4>Quality metrics</h4>
                <table>
                    <tr>
                        <th>Exact match</th>
                        <td>{escape(_display(example.exact_match))}</td>
                    </tr>
                    <tr>
                        <th>Token F1</th>
                        <td>{escape(_display(example.token_f1))}</td>
                    </tr>
                    <tr>
                        <th>Fact coverage</th>
                        <td>{escape(_display(example.fact_coverage))}</td>
                    </tr>
                </table>
                <h4>Performance</h4>
                <table>
                    <tr>
                        <th>Wall time (seconds)</th>
                        <td>
                            {escape(_display(example.average_wall_time_seconds))}
                        </td>
                    </tr>
                    <tr>
                        <th>Generation time (seconds)</th>
                        <td>
                            {escape(_display(example.average_generation_time_seconds))}
                        </td>
                    </tr>
                    <tr>
                        <th>Prompt tokens</th>
                        <td>
                            {escape(_display(example.average_prompt_tokens))}
                        </td>
                    </tr>
                    <tr>
                        <th>Completion tokens</th>
                        <td>
                            {escape(_display(example.average_completion_tokens))}
                        </td>
                    </tr>
                    <tr>
                        <th>Tokens per second</th>
                        <td>
                            {escape(_display(example.average_tokens_per_second))}
                        </td>
                    </tr>
                </table>
            </section>
            """
        )

    examples_html = "\n".join(example_sections)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>EvalForge Benchmark Report</title>
    <style>
        :root {{
            color-scheme: light;
            font-family: Arial, sans-serif;
            background: #f4f6f9;
            color: #1f2937;
        }}
        body {{
            margin: 0;
            padding: 32px 16px;
        }}
        main {{
            max-width: 1100px;
            margin: auto;
            background: white;
            padding: 32px;
            border-radius: 12px;
            box-shadow: 0 2px 12px rgba(0, 0, 0, 0.06);
        }}
        h1, h2, h3 {{
            color: #17365d;
        }}
        .metadata, .example {{
            margin-top: 24px;
            padding: 20px;
            background: #f8fafc;
            border: 1px solid #e5e7eb;
            border-radius: 8px;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 16px 0;
        }}
        th, td {{
            text-align: left;
            padding: 10px;
            border-bottom: 1px solid #e5e7eb;
            overflow-wrap: anywhere;
        }}
        th {{
            width: 40%;
            background: #f1f5f9;
        }}
        pre {{
            white-space: pre-wrap;
            overflow-wrap: anywhere;
            padding: 14px;
            background: #eef2f7;
            border-radius: 6px;
        }}
        .response {{
            margin: 12px 0;
        }}
        footer {{
            margin-top: 32px;
            color: #64748b;
            font-size: 13px;
        }}
        @media (max-width: 650px) {{
            main {{
                padding: 18px;
            }}
            body {{
                padding: 12px;
            }}
        }}
        @media print {{
            body {{
                background: white;
                padding: 0;
            }}
            main {{
                box-shadow: none;
            }}
            .example {{
                break-inside: avoid;
            }}
        }}
    </style>
</head>
<body>
<main>
    <h1>EvalForge Benchmark Report</h1>
    <section class="metadata">
        <h2>Run information</h2>
        <p><strong>Run ID:</strong> {escape(str(run.run_id))}</p>
        <p><strong>Model:</strong> {escape(str(run.model))}</p>
        <p><strong>Dataset:</strong> {escape(str(run.dataset_path))}</p>
        <p><strong>Dataset SHA-256:</strong> {escape(str(run.dataset_hash))}</p>
        <p><strong>Started:</strong> {escape(str(run.started_at))}</p>
        <p><strong>Completed:</strong> {escape(str(run.completed_at))}</p>
        <p><strong>Duration:</strong> {escape(_display(run.duration_seconds))} s</p>
    </section>
    <section>
        <h2>Aggregate metrics</h2>
        <table>{summary_html}</table>
    </section>
    <section>
        <h2>Individual evaluation results</h2>
        {examples_html or "<p>No example results recorded.</p>"}
    </section>
    <footer>
        Generated by EvalForge. Evaluation metrics are indicators,
        not proof of factual correctness.
    </footer>
</main>
</body>
</html>
"""
