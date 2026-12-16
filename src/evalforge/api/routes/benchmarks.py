from collections.abc import Generator

import httpx
from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from sqlalchemy.orm import Session, sessionmaker

from evalforge.api.schemas import (
    BenchmarkRunCreate,
    BenchmarkRunDetailRead,
    BenchmarkRunRead,
)
from evalforge.engine.runner import BenchmarkRunner
from evalforge.providers.base import BaseLLMProvider
from evalforge.reporting.csv_report import render_csv_report
from evalforge.reporting.html_report import render_html_report
from evalforge.reporting.json_report import render_json_report
from evalforge.storage.models import BenchmarkRun
from evalforge.storage.repository import BenchmarkRepository

router = APIRouter(
    prefix="/api/v1/benchmarks",
    tags=["benchmarks"],
)


def get_repository(request: Request) -> Generator[BenchmarkRepository]:
    """Provide a database repository for an API request."""

    session_factory: sessionmaker[Session] = request.app.state.session_factory
    session = session_factory()

    try:
        yield BenchmarkRepository(session)
    finally:
        session.close()


def _get_existing_run(
    run_id: str,
    repository: BenchmarkRepository,
) -> BenchmarkRun:
    """Retrieve a benchmark run or raise a not-found response."""

    run = repository.get_run(run_id)

    if run is None:
        raise HTTPException(
            status_code=404,
            detail=f"Benchmark run '{run_id}' was not found.",
        )

    return run


@router.post(
    "",
    response_model=BenchmarkRunDetailRead,
    status_code=201,
)
async def create_benchmark(
    payload: BenchmarkRunCreate,
    request: Request,
    repository: BenchmarkRepository = Depends(get_repository),
) -> BenchmarkRun:
    """Execute a dataset benchmark and persist its results."""

    provider: BaseLLMProvider = request.app.state.provider

    runner = BenchmarkRunner(
        provider=provider,
        model=payload.model,
        temperature=payload.temperature,
        max_tokens=payload.max_tokens,
        repeat_count=payload.repeat_count,
        warmup_count=payload.warmup_count,
    )

    try:
        result = await runner.run_dataset(payload.dataset_path)
        return repository.save_run(result)

    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail=f"Dataset file was not found: {payload.dataset_path}",
        ) from exc

    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Model provider request failed: {exc}",
        ) from exc


@router.get(
    "",
    response_model=list[BenchmarkRunRead],
)
def list_benchmarks(
    limit: int = Query(default=20, ge=1, le=100),
    repository: BenchmarkRepository = Depends(get_repository),
) -> list[BenchmarkRun]:
    """List recent benchmark runs."""

    return repository.list_runs(limit=limit)


@router.get(
    "/{run_id}",
    response_model=BenchmarkRunDetailRead,
)
def get_benchmark(
    run_id: str,
    repository: BenchmarkRepository = Depends(get_repository),
) -> BenchmarkRun:
    """Retrieve a benchmark run and its example results."""

    return _get_existing_run(run_id, repository)


@router.get(
    "/{run_id}/reports/json",
    response_class=Response,
)
def download_json_report(
    run_id: str,
    repository: BenchmarkRepository = Depends(get_repository),
) -> Response:
    """Download a complete JSON report for a benchmark run."""

    run = _get_existing_run(run_id, repository)

    return Response(
        content=render_json_report(run),
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="evalforge-{run_id}.json"'},
    )


@router.get(
    "/{run_id}/reports/csv",
    response_class=Response,
)
def download_csv_report(
    run_id: str,
    repository: BenchmarkRepository = Depends(get_repository),
) -> Response:
    """Download a CSV report for a benchmark run."""

    run = _get_existing_run(run_id, repository)

    return Response(
        content=render_csv_report(run),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="evalforge-{run_id}.csv"'},
    )


@router.get(
    "/{run_id}/reports/html",
    response_class=Response,
)
def download_html_report(
    run_id: str,
    repository: BenchmarkRepository = Depends(get_repository),
) -> Response:
    """Download a self-contained HTML report for a benchmark run."""

    run = _get_existing_run(run_id, repository)

    return Response(
        content=render_html_report(run),
        media_type="text/html; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="evalforge-{run_id}.html"'},
    )


@router.delete(
    "/{run_id}",
    status_code=204,
)
def delete_benchmark(
    run_id: str,
    repository: BenchmarkRepository = Depends(get_repository),
) -> Response:
    """Delete a benchmark run."""

    deleted = repository.delete_run(run_id)

    if not deleted:
        raise HTTPException(
            status_code=404,
            detail=f"Benchmark run '{run_id}' was not found.",
        )

    return Response(status_code=204)
