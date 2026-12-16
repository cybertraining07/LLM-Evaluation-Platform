import csv
import io
import json
from datetime import UTC, datetime

from fastapi.testclient import TestClient

from evalforge.api.app import create_app
from evalforge.providers.base import (
    BaseLLMProvider,
    GenerationRequest,
    GenerationResult,
    ModelInfo,
)
from evalforge.storage.models import BenchmarkRun, ExampleResultRecord


class FakeProvider(BaseLLMProvider):
    """Deterministic provider for API integration tests."""

    def __init__(self) -> None:
        self.calls = 0
        self.closed = False

    async def list_models(self) -> list[ModelInfo]:
        return [
            ModelInfo(
                name="Fake Model",
                model_id="fake-model",
            )
        ]

    async def generate(
        self,
        request: GenerationRequest,
    ) -> GenerationResult:
        self.calls += 1

        return GenerationResult(
            model=request.model,
            response="Ottawa is the capital of Canada.",
            total_duration_seconds=1.2,
            generation_duration_seconds=1.0,
            prompt_tokens=12,
            completion_tokens=8,
            tokens_per_second=8.0,
            wall_time_seconds=1.2,
        )

    async def close(self) -> None:
        self.closed = True


def create_test_run(session_factory, run_id: str = "test-run-001") -> None:
    now = datetime.now(UTC)

    run = BenchmarkRun(
        run_id=run_id,
        model="qwen3:4b-instruct",
        dataset_path="data/datasets/test.jsonl",
        dataset_hash="a" * 64,
        started_at=now,
        completed_at=now,
        duration_seconds=1.25,
        total_examples=1,
        summary={
            "total_examples": 1,
            "exact_match": 1.0,
            "token_f1": 1.0,
            "fact_coverage": 1.0,
        },
    )

    run.examples.append(
        ExampleResultRecord(
            example_id="example-001",
            prompt="What is Python?",
            expected_answer="A programming language.",
            responses=["A programming language."],
            exact_match=1.0,
            token_f1=1.0,
            fact_coverage=1.0,
            average_wall_time_seconds=1.25,
            average_generation_time_seconds=1.1,
            average_prompt_tokens=10.0,
            average_completion_tokens=5.0,
            average_tokens_per_second=4.5,
            metadata_json={},
        )
    )

    session = session_factory()

    try:
        session.add(run)
        session.commit()
    finally:
        session.close()


def create_test_dataset(tmp_path) -> str:
    dataset_path = tmp_path / "test_dataset.jsonl"

    example = {
        "id": "canada-capital",
        "prompt": "What is the capital of Canada?",
        "expected_answer": "Ottawa is the capital of Canada.",
        "expected_facts": [
            "Ottawa is the capital of Canada.",
        ],
        "metadata": {
            "category": "geography",
        },
    }

    dataset_path.write_text(
        json.dumps(example) + "\n",
        encoding="utf-8",
    )

    return str(dataset_path)


def test_app_initializes_database_and_health_endpoint(tmp_path):
    database_path = tmp_path / "api_test.db"
    database_url = f"sqlite:///{database_path.as_posix()}"

    application = create_app(database_url=database_url)

    with TestClient(application) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "database": "connected",
    }
    assert database_path.exists()


def test_list_benchmarks_endpoint(tmp_path):
    database_url = f"sqlite:///{(tmp_path / 'list_test.db').as_posix()}"
    application = create_app(database_url=database_url)

    with TestClient(application) as client:
        create_test_run(application.state.session_factory)

        response = client.get("/api/v1/benchmarks")

    assert response.status_code == 200

    data = response.json()

    assert len(data) == 1
    assert data[0]["run_id"] == "test-run-001"
    assert data[0]["model"] == "qwen3:4b-instruct"


def test_get_benchmark_endpoint_includes_examples(tmp_path):
    database_url = f"sqlite:///{(tmp_path / 'detail_test.db').as_posix()}"
    application = create_app(database_url=database_url)

    with TestClient(application) as client:
        create_test_run(application.state.session_factory)

        response = client.get("/api/v1/benchmarks/test-run-001")

    assert response.status_code == 200

    data = response.json()

    assert data["run_id"] == "test-run-001"
    assert len(data["examples"]) == 1
    assert data["examples"][0]["example_id"] == "example-001"
    assert data["examples"][0]["exact_match"] == 1.0


def test_get_missing_benchmark_returns_404(tmp_path):
    database_url = f"sqlite:///{(tmp_path / 'missing_test.db').as_posix()}"
    application = create_app(database_url=database_url)

    with TestClient(application) as client:
        response = client.get("/api/v1/benchmarks/unknown-run")

    assert response.status_code == 404
    assert "was not found" in response.json()["detail"]


def test_delete_benchmark_endpoint(tmp_path):
    database_url = f"sqlite:///{(tmp_path / 'delete_test.db').as_posix()}"
    application = create_app(database_url=database_url)

    with TestClient(application) as client:
        create_test_run(application.state.session_factory)

        response = client.delete("/api/v1/benchmarks/test-run-001")
        detail_response = client.get("/api/v1/benchmarks/test-run-001")

    assert response.status_code == 204
    assert detail_response.status_code == 404


def test_delete_missing_benchmark_returns_404(tmp_path):
    database_url = f"sqlite:///{(tmp_path / 'delete_missing_test.db').as_posix()}"
    application = create_app(database_url=database_url)

    with TestClient(application) as client:
        response = client.delete("/api/v1/benchmarks/unknown-run")

    assert response.status_code == 404


def test_list_benchmarks_rejects_invalid_limit(tmp_path):
    database_url = f"sqlite:///{(tmp_path / 'limit_test.db').as_posix()}"
    application = create_app(database_url=database_url)

    with TestClient(application) as client:
        response = client.get("/api/v1/benchmarks?limit=0")

    assert response.status_code == 422


def test_create_benchmark_endpoint_persists_results(tmp_path):
    database_url = f"sqlite:///{(tmp_path / 'create_test.db').as_posix()}"
    dataset_path = create_test_dataset(tmp_path)

    fake_provider = FakeProvider()

    application = create_app(
        database_url=database_url,
        provider_factory=lambda: fake_provider,
    )

    payload = {
        "dataset_path": dataset_path,
        "model": "fake-model",
        "temperature": 0.0,
        "max_tokens": 128,
        "repeat_count": 2,
        "warmup_count": 1,
    }

    with TestClient(application) as client:
        response = client.post(
            "/api/v1/benchmarks",
            json=payload,
        )

        assert fake_provider.calls == 3

        data = response.json()

        assert response.status_code == 201
        assert data["model"] == "fake-model"
        assert data["total_examples"] == 1
        assert len(data["examples"]) == 1

        example = data["examples"][0]

        assert example["example_id"] == "canada-capital"
        assert example["prompt"] == "What is the capital of Canada?"
        assert len(example["responses"]) == 2
        assert example["fact_coverage"] == 1.0
        assert example["metadata_json"]["expected_facts"] == ["Ottawa is the capital of Canada."]

        run_id = data["run_id"]

        detail_response = client.get(f"/api/v1/benchmarks/{run_id}")

        assert detail_response.status_code == 200
        assert detail_response.json()["run_id"] == run_id

        list_response = client.get("/api/v1/benchmarks")

        assert list_response.status_code == 200
        assert any(item["run_id"] == run_id for item in list_response.json())

    assert fake_provider.closed is True


def test_create_benchmark_returns_404_for_missing_dataset(tmp_path):
    database_url = f"sqlite:///{(tmp_path / 'missing_dataset.db').as_posix()}"

    application = create_app(
        database_url=database_url,
        provider_factory=FakeProvider,
    )

    payload = {
        "dataset_path": str(tmp_path / "does_not_exist.jsonl"),
        "model": "fake-model",
    }

    with TestClient(application) as client:
        response = client.post(
            "/api/v1/benchmarks",
            json=payload,
        )

    assert response.status_code == 404
    assert "Dataset file was not found" in response.json()["detail"]


def test_create_benchmark_rejects_invalid_parameters(tmp_path):
    database_url = f"sqlite:///{(tmp_path / 'invalid_params.db').as_posix()}"

    application = create_app(
        database_url=database_url,
        provider_factory=FakeProvider,
    )

    payload = {
        "dataset_path": "data/datasets/test.jsonl",
        "model": "fake-model",
        "temperature": 0.0,
        "max_tokens": 128,
        "repeat_count": 0,
        "warmup_count": 1,
    }

    with TestClient(application) as client:
        response = client.post(
            "/api/v1/benchmarks",
            json=payload,
        )

    assert response.status_code == 422


def test_download_json_report_endpoint(tmp_path):
    database_url = f"sqlite:///{(tmp_path / 'json_report.db').as_posix()}"
    application = create_app(database_url=database_url)

    with TestClient(application) as client:
        create_test_run(application.state.session_factory)

        response = client.get("/api/v1/benchmarks/test-run-001/reports/json")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/json")
    assert "attachment" in response.headers["content-disposition"]

    data = response.json()

    assert data["run"]["run_id"] == "test-run-001"
    assert data["examples"][0]["example_id"] == "example-001"


def test_download_csv_report_endpoint(tmp_path):
    database_url = f"sqlite:///{(tmp_path / 'csv_report.db').as_posix()}"
    application = create_app(database_url=database_url)

    with TestClient(application) as client:
        create_test_run(application.state.session_factory)

        response = client.get("/api/v1/benchmarks/test-run-001/reports/csv")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/csv")
    assert "attachment" in response.headers["content-disposition"]

    rows = list(csv.DictReader(io.StringIO(response.text)))

    assert len(rows) == 1
    assert rows[0]["run_id"] == "test-run-001"
    assert rows[0]["example_id"] == "example-001"


def test_download_html_report_endpoint(tmp_path):
    database_url = f"sqlite:///{(tmp_path / 'html_report.db').as_posix()}"
    application = create_app(database_url=database_url)

    with TestClient(application) as client:
        create_test_run(application.state.session_factory)

        response = client.get("/api/v1/benchmarks/test-run-001/reports/html")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "attachment" in response.headers["content-disposition"]
    assert "<!DOCTYPE html>" in response.text
    assert "test-run-001" in response.text
    assert "example-001" in response.text


def test_download_missing_json_report_returns_404(tmp_path):
    database_url = f"sqlite:///{(tmp_path / 'missing_json.db').as_posix()}"
    application = create_app(database_url=database_url)

    with TestClient(application) as client:
        response = client.get("/api/v1/benchmarks/unknown-run/reports/json")

    assert response.status_code == 404


def test_download_missing_csv_report_returns_404(tmp_path):
    database_url = f"sqlite:///{(tmp_path / 'missing_csv.db').as_posix()}"
    application = create_app(database_url=database_url)

    with TestClient(application) as client:
        response = client.get("/api/v1/benchmarks/unknown-run/reports/csv")

    assert response.status_code == 404


def test_download_missing_html_report_returns_404(tmp_path):
    database_url = f"sqlite:///{(tmp_path / 'missing_html.db').as_posix()}"
    application = create_app(database_url=database_url)

    with TestClient(application) as client:
        response = client.get("/api/v1/benchmarks/unknown-run/reports/html")

    assert response.status_code == 404
