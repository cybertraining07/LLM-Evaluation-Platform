\# EvalForge



\*\*A reproducible LLM evaluation and benchmarking platform built with Python.\*\*



EvalForge is an extensible evaluation platform for running, measuring, comparing, and tracking Large Language Model (LLM) performance. It combines automated benchmark execution, configurable evaluation metrics, persistent experiment history, a REST API, and an interactive Streamlit dashboard.



The goal is to make LLM evaluation more transparent, repeatable, and measurable.



\## Key Features



\- \*\*LLM provider integration:\*\* Connect to locally hosted models through Ollama.

\- \*\*Automated benchmarking:\*\* Evaluate models against structured JSONL datasets.

\- \*\*Configurable execution:\*\* Control temperature, maximum output tokens, warmup runs, and measured repetitions.

\- \*\*Quality metrics:\*\* Measure exact match, token-level F1, and expected-fact coverage.

\- \*\*Performance metrics:\*\* Track latency, token usage, and generation throughput.

\- \*\*Reproducibility:\*\* Calculate SHA-256 dataset hashes to identify benchmark inputs.

\- \*\*Experiment persistence:\*\* Store benchmark runs and individual evaluation results in SQLite.

\- \*\*Benchmark comparison:\*\* Compare historical runs across quality and performance metrics.

\- \*\*Interactive dashboard:\*\* Explore benchmark history, metrics, individual results, and comparisons.

\- \*\*Report generation:\*\* Export benchmark results in JSON, CSV, and HTML formats.

\- \*\*Automated testing:\*\* Unit and integration tests validate core functionality and API behavior.



\## Architecture



EvalForge uses a modular architecture that separates model providers, dataset handling, evaluation execution, metrics, storage, reporting, and API functionality.



```text

EvalForge

│

├── src/evalforge/

│   ├── api/

│   │   └── routes/

│   ├── providers/

│   ├── datasets/

│   ├── engine/

│   ├── metrics/

│   ├── storage/

│   └── reporting/

│

├── dashboard/

│   ├── app.py

│   └── pages/

│

├── data/

│   ├── datasets/

│   └── database/

│

├── reports/

│   ├── json/

│   ├── csv/

│   └── html/

│

├── tests/

│   ├── unit/

│   ├── integration/

│   └── fixtures/

│

├── configs/

├── docs/

├── scripts/

├── pyproject.toml

└── README.md

```



\## Technology Stack



| Area | Technologies |

|---|---|

| Language | Python 3.13 |

| API | FastAPI, Uvicorn |

| Model inference | Ollama |

| Validation and configuration | Pydantic |

| Database | SQLite, SQLAlchemy |

| Data processing | Pandas, NumPy |

| Dashboard | Streamlit, Plotly |

| HTTP communication | HTTPX |

| Testing | Pytest, pytest-asyncio |

| Code quality | Ruff |



\## Supported Models



EvalForge currently integrates with Ollama and has been configured to work with:



\- Qwen3 4B Instruct

\- Qwen3 4B OpenHands



Additional models can be evaluated when available through the configured Ollama provider.



\## Evaluation Metrics



EvalForge measures model quality and execution performance.



\### Quality metrics



| Metric | Description |

|---|---|

| Exact Match | Checks whether a generated answer matches the expected answer after normalization. |

| Token F1 | Measures token-level precision and recall using F1. |

| Fact Coverage | Measures lexical coverage of expected facts in generated responses. |



\*\*Metric interpretation:\*\* Fact Coverage is currently a lexical baseline. It does not independently verify semantic equivalence or factual correctness. Exact Match is also strict and may not reward valid alternative wording.



\### Performance metrics



\- Average wall-clock latency

\- Median latency

\- 95th-percentile latency

\- Average generation time

\- Prompt token usage

\- Completion token usage

\- Tokens generated per second



Warmup executions are excluded from measured repetitions to help make benchmark comparisons more meaningful.



Performance results can vary with hardware, model configuration, system load, and inference conditions. Small benchmark samples should not be treated as definitive performance estimates.



\## Benchmark Workflow



1\. Prepare a structured JSONL evaluation dataset.

2\. Select an available Ollama model.

3\. Configure generation and repetition settings.

4\. Execute the benchmark.

5\. Calculate quality and performance metrics.

6\. Persist results and dataset metadata in SQLite.

7\. Compare results with previous benchmark runs.

8\. Export reports in JSON, CSV, or HTML.



Each benchmark run receives a unique identifier and records its dataset SHA-256 hash.



\## Dataset Format



Evaluation datasets use JSONL, with one JSON object per line.



Example:



```json

{"id":"example-001","prompt":"What is machine learning?","expected\_answer":"Machine learning is a field of AI that enables systems to learn from data.","expected\_facts":\["Machine learning is part of artificial intelligence.","Machine learning systems learn from data."]}

{"id":"example-002","prompt":"What is Python?","expected\_answer":"Python is a general-purpose programming language.","expected\_facts":\["Python is a programming language."]}

```



The loader supports optional expected answers, expected facts, and metadata.



\## Getting Started



\### Requirements



\- Python 3.13

\- Git

\- Ollama

\- At least one compatible model downloaded in Ollama



\### 1. Clone the repository



```powershell

git clone https://github.com/cybertraining07/LLM-Evaluation-Platform.git

cd LLM-Evaluation-Platform

```



\### 2. Create and activate a virtual environment



```powershell

python -m venv .venv

.venv\\Scripts\\Activate.ps1

```



\### 3. Install dependencies



```powershell

python -m pip install fastapi "uvicorn\[standard]" httpx pydantic pydantic-settings sqlalchemy pandas numpy plotly streamlit typer rich jinja2 psutil pytest pytest-cov pytest-asyncio ruff mypy

```



\### 4. Configure environment variables



Copy the example configuration:



```powershell

Copy-Item .env.example .env

```



The default configuration uses:



```dotenv

APP\_NAME=EvalForge

APP\_ENV=development

API\_HOST=127.0.0.1

API\_PORT=8000



OLLAMA\_BASE\_URL=http://localhost:11434

OLLAMA\_TIMEOUT=180



DATABASE\_URL=sqlite:///./data/database/evalforge.db



DEFAULT\_TEMPERATURE=0

DEFAULT\_MAX\_TOKENS=512

DEFAULT\_REPEAT\_COUNT=3

DEFAULT\_WARMUP\_COUNT=1

```



Ensure Ollama is running and the required model is available.



For example:



```powershell

ollama pull qwen3:4b-instruct

```



\### 5. Start the API



In the project directory, activate the virtual environment and run:



```powershell

$env:PYTHONPATH = "src"

uvicorn evalforge.api.app:app --reload

```



The API will be available at:



`http://127.0.0.1:8000`



Interactive API documentation:



`http://127.0.0.1:8000/docs`



Health check:



`http://127.0.0.1:8000/health`



\### 6. Start the dashboard



Open a second PowerShell terminal, activate the virtual environment, navigate to the project directory, and run:



```powershell

.venv\\Scripts\\Activate.ps1

streamlit run dashboard/app.py

```



The dashboard will be available at:



`http://localhost:8501`



\## API Endpoints



| Method | Endpoint | Purpose |

|---|---|---|

| GET | `/health` | Check API and database health |

| POST | `/api/v1/benchmarks` | Execute and save a benchmark |

| GET | `/api/v1/benchmarks` | List benchmark runs |

| GET | `/api/v1/benchmarks/{run\_id}` | Retrieve benchmark details |

| DELETE | `/api/v1/benchmarks/{run\_id}` | Delete a benchmark run |

| GET | `/api/v1/benchmarks/{run\_id}/reports/json` | Download JSON report |

| GET | `/api/v1/benchmarks/{run\_id}/reports/csv` | Download CSV report |

| GET | `/api/v1/benchmarks/{run\_id}/reports/html` | View or download HTML report |



\## Testing and Code Quality



Run the automated test suite:



```powershell

pytest -q

```



Run Ruff lint checks:



```powershell

ruff check src tests dashboard

```



Check formatting:



```powershell

ruff format --check src tests dashboard

```



Check Python dependencies:



```powershell

python -m pip check

```



The current development checkpoint has \*\*66 passing tests\*\* covering core evaluation logic, storage, reporting, and API integration.



\## Project Status



\*\*Core platform implemented.\*\*



Completed capabilities include:



\- Ollama provider integration

\- Dataset loading and hashing

\- Repeated benchmark execution

\- Quality and performance metrics

\- SQLite experiment persistence

\- FastAPI benchmark endpoints

\- JSON, CSV, and HTML report generation

\- Streamlit benchmark dashboard

\- Historical benchmark comparison

\- Unit and integration test coverage



\## Future Development



Potential improvements include:



\- Additional model-provider integrations

\- Semantic similarity and embedding-based evaluation

\- LLM-as-a-judge evaluation

\- More advanced statistical benchmark analysis

\- Dataset management and validation tools

\- Benchmark visualization enhancements

\- Automated experiment scheduling

## Dashboard Screenshots

### Benchmark Overview

![EvalForge benchmark overview](docs/images/overview.png)

### Benchmark Run Comparison

![EvalForge comparison dashboard](docs/images/comparison.jpeg)

### Individual Benchmark Results

![EvalForge individual benchmark details](docs/images/benchmark-details.png)



\## License



This project is licensed under the MIT License.

