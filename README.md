# AI Evaluation Harness

Automated testing for LLM and RAG applications. You keep a **golden dataset** of questions with known answers,
point the harness at an AI app, and it scores every answer, compares the result with a previous version, and
**fails the build** when quality drops below thresholds you set.

It runs entirely on your own machine: local judge models through Ollama, SQLite for storage, and no paid API.

```text
golden dataset ──► AI app (HTTP / LangChain / LangGraph / mock) ──► answers
                                                                      │
              DeepEval · RAGAS · lexical metrics (judge: local Ollama) ▼
                                                                    scores
                          baseline run ──► regression check ──► quality gate ──► PASSED / FAILED
                                                                      │
                                    reports (HTML · JSON · CSV) · dashboard · Prometheus · CI
```

## What it can and cannot do

- It measures answer correctness, relevancy, faithfulness, retrieval quality and hallucination handling, and it
  catches regressions between versions of your app. See [`docs/metrics.md`](docs/metrics.md) for what each metric
  measures and where it falls short.
- **LLM-judged scores are only as good as the judge.** Small local models can be inconsistent. Use them as a signal,
  compare runs made with the same judge, and read the failed cases yourself.
- The built-in **mock app** is a keyword-matching demo with known weaknesses. It exists so the pipeline works without
  any model. Test your own app through the HTTP or Python connector.
- There is no login. Run it on your own machine or a private network.

## Quick start (Windows PowerShell)

You need Python 3.11 or 3.12 (3.13 works for the core app; the DeepEval/RAGAS install is safest on 3.12) and Git.

```powershell
git clone <your-repo-url> ai-evaluation-harness
cd ai-evaluation-harness
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1                     # the prompt should now start with (.venv)
python -m pip install --upgrade pip
pip install -r requirements-eval.txt -r requirements-dashboard.txt
copy .env.example .env
python -m pytest -q                              # everything should pass, no model needed
python -m scripts.load_golden                    # loads the 104-case sample dataset
```

Which requirements file do I need?

| You want | Install |
|---|---|
| The API and the fast metrics | `requirements.txt` |
| plus the dashboard | `requirements-dashboard.txt` |
| plus DeepEval and RAGAS metrics | `requirements-eval.txt` |
| plus local embeddings for `ragas_answer_relevancy` | `requirements-embeddings.txt` (large, pulls in torch) |

Start it in two terminals (venv active in both):

```powershell
python -m uvicorn backend.main:app               # API and Swagger UI: http://127.0.0.1:8000/docs
python -m streamlit run dashboard/app.py         # dashboard:          http://localhost:8501
```

### Your first evaluation and regression check

1. Dashboard, **Run evaluation**: dataset `golden-qa`, the built-in mock app, name `demo-rag`, version `1.0`, **Start evaluation**.
2. **Regression analysis**: click **Make this run the baseline**.
3. **Run evaluation** again with the *degraded* mock app, the same name `demo-rag`, version `2.0`. It finishes with a red
   **Quality gate: FAILED**, and **Regression analysis** shows which scores and test cases got worse.

### LLM-judged metrics (optional)

Install [Ollama](https://ollama.com), then `ollama pull llama3.1:8b` (about 5 GB; set `EVAL_JUDGE_MODEL` for another
model). `GET /evaluation/judge` tells you whether it is ready. Name the metrics in the run, for example
`deepeval_faithfulness` or `ragas_context_recall`, and start with a small sample (`limit_cases`): each test case costs
several model calls.

## How it is organised

| Module | Where |
|---|---|
| Dataset manager, test cases (CRUD, JSON/CSV import and export, validation) | `backend/services/dataset_io.py`, `repository.py` |
| AI application connectors (mock, HTTP, LangChain/LangGraph/Python) | `connectors/` |
| Evaluation engine and metric registry | `evaluation/engine.py`, `registry.py` |
| Lexical metrics, DeepEval and RAGAS metrics | `evaluation/custom_metrics.py`, `deepeval_metrics.py`, `ragas_metrics.py` |
| Regression detection and quality gates | `evaluation/regression.py` |
| Evaluation history (SQLite, SQLAlchemy) | `database/`, `backend/services/run_service.py` |
| Report generator (HTML, JSON, CSV) | `evaluation/reports.py` |
| FastAPI backend | `backend/` |
| Streamlit dashboard (6 pages) | `dashboard/` |
| Prometheus metrics, Grafana dashboard | `backend/metrics.py`, `monitoring/` |
| CI/CD | `.github/workflows/ci.yml`, `scripts/ci_eval.py`, `ci/` |

```text
ai-evaluation-harness/
├── backend/            FastAPI app: api/ (routes), schemas/ (Pydantic), services/ (logic), metrics.py, config.py
├── connectors/         base.py, mock_connector.py, api_connector.py (HTTP), langchain_connector.py
├── evaluation/         engine.py, registry.py, *_metrics.py, regression.py, reports.py, judge.py
├── database/           db.py (engine, in-place upgrades), models.py
├── dashboard/          app.py, api_client.py, ui.py, views/ (one file per page)
├── data/               golden_dataset.json (104 cases), sample_dataset.csv, knowledge_base.json, build_golden.py
├── ci/                 gate.json (thresholds), baseline.json (accepted scores)
├── scripts/            load_golden.py, report.py, ci_eval.py
├── monitoring/         Prometheus config, Grafana provisioning and dashboard, docker-compose for both
├── examples/reports/   a passing and a failing report, made by the CI command
├── docs/               metrics.md
├── tests/              unit, API, dashboard and CI-command tests (a simulated Ollama, no model needed)
├── .github/workflows/  ci.yml
├── Dockerfile, docker-compose.yml, requirements*.txt, .env.example
```

## Using it

### Datasets

JSON (a list, or `{"test_cases": [...]}`) or CSV. Required fields are `case_id` and `question`. Other fields:
`expected_answer`, `expected_context`, `expected_sources`, `category`, `metadata`. In CSV, list columns can be JSON
arrays or `a||b||c`. Categories: `general_qa`, `rag_qa`, `hallucination`, `context_relevance`,
`factual_correctness`, `retrieval_quality`, `unanswerable`. Upload from the dashboard, or
`POST /datasets/upload`. `data/build_golden.py` shows how the sample set is built.

### Testing your own app

*Over HTTP* (any language): in **Run evaluation** choose *HTTP API*, or call `POST /runs` with

```json
{"dataset_id": 1, "app_name": "my-app", "app_version": "1.0",
 "connector": {"type": "http", "url": "http://localhost:9000/chat",
               "request_template": {"input": "{{question}}"},
               "headers": {"Authorization": "Bearer ${MY_APP_TOKEN}"},
               "answer_path": "choices.0.message.content",
               "context_path": "retrieved", "sources_path": "source_ids"}}
```

`answer_path`, `context_path` and `sources_path` are dotted paths into the JSON response. Secrets are written as
`${ENV_NAME}` and read from the server's environment; literal header values are masked in stored run configs.

*Try the HTTP connector without your own app first:* `examples/demo_app.py` is a tiny separate web service (the mock
app behind `POST /chat`). Start it with `python -m uvicorn examples.demo_app:app --port 9000` (set `DEMO_DEGRADED=true`
for a worse version), then in **Run evaluation** choose *HTTP API* with URL `http://127.0.0.1:9000/chat`, request body
`{"question": "{{question}}"}`, answer path `answer`, context path `context`, sources path `sources`.

*A LangChain or LangGraph app* (anything with `.invoke()`): start the API with `EVAL_ALLOW_PYTHON_CONNECTORS=true` and
use `{"type": "python", "target": "my_package.module:chain"}`. The target can be a runnable, a connector or a factory.

### Quality gates and baselines

Every run gets a verdict from a **gate**: absolute limits (minimum score, maximum error rate) plus tolerances against a
**baseline** run (overall drop, per-dimension drop, pass-rate drop, latency, tokens, cost, number of regressed cases).
`POST /runs/{id}/baseline` flags a run as the baseline for its app and dataset version; later runs are compared with it
automatically. Gates are managed with `GET/PUT/DELETE /gates/{name}`. A run keeps a copy of the gate it was judged with.
A candidate that skips a metric the baseline ran fails the `same_metrics` check, so dropping a metric can't hide a regression.

### Reports

`GET /runs/{id}/report?format=html|json|csv`, the dashboard download buttons, or
`python -m scripts.report --run 5 --check` (writes the files into `reports/` and exits with 1 if the gate failed).
Reports hold the summary, metric scores, gate checks, regression section, failed cases, hallucination and retrieval
examples, run and dataset details, duration and recommendations. See [`examples/reports/`](examples/reports).

## API overview

Full interactive documentation is at `/docs` (Swagger UI).

| Area | Endpoints |
|---|---|
| Datasets | `GET /datasets`, `POST /datasets/upload`, `GET/DELETE /datasets/{id}`, `GET /datasets/{id}/export` |
| Test cases | `GET/POST /datasets/{id}/cases`, `GET/PUT/DELETE /datasets/{id}/cases/{case_id}` |
| Evaluation | `GET /evaluation/metrics`, `GET /evaluation/judge`, `POST /runs`, `GET /runs`, `GET/DELETE /runs/{id}`, `GET /runs/{id}/results` |
| Regression | `POST/DELETE /runs/{id}/baseline`, `POST /runs/{id}/evaluate`, `GET /compare`, `GET/PUT/DELETE /gates/{name}` |
| Reports | `GET /runs/{id}/report` |
| System | `GET /health`, `GET /metrics` (Prometheus) |

## Configuration

Set in `.env` or the environment (see `.env.example`).

| Variable | Default | Meaning |
|---|---|---|
| `EVAL_DATABASE_URL` | `sqlite:///.../evalharness.db` | where runs and datasets are stored |
| `EVAL_MAX_UPLOAD_MB` | `5` | dataset upload size limit |
| `EVAL_LOG_LEVEL` | `INFO` | logging level |
| `EVAL_ALLOW_PYTHON_CONNECTORS` | `false` | allow `{"type": "python"}` connectors |
| `EVAL_OLLAMA_BASE_URL` | `http://localhost:11434` | the judge model server |
| `EVAL_JUDGE_MODEL` | `llama3.1:8b` | the judge model |
| `EVAL_JUDGE_TIMEOUT_S` | `180` | per-call timeout for the judge |
| `EVAL_EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | local embeddings for `ragas_answer_relevancy` |
| `EVAL_API_URL` | `http://127.0.0.1:8000` | where the dashboard finds the API |

## Continuous integration

`.github/workflows/ci.yml` runs on every push and pull request:

| Job | What it does |
|---|---|
| **Unit tests** | installs everything and runs `pytest` on Python 3.11 and 3.12. Uses a simulated Ollama: no model, no cost. |
| **Quality gate** | loads the golden dataset, runs the evaluation, compares with `ci/baseline.json` using the thresholds in `ci/gate.json`, writes the HTML/JSON/CSV reports (uploaded as the `evaluation-reports` artifact and summarised on the run page), and **fails the build if the gate fails**. |
| **Docker image builds** | builds the image and checks that `/health` answers. |
| **Publish image** | off by default. With the repository variable `PUBLISH_IMAGE=true` it pushes the image to GitHub Container Registry on `main`, and only after every job above passed. A failed gate stops the pipeline before it. |
| **Integration tests / LLM quality gate** | off by default. Need a self-hosted runner that can reach Ollama (see below). |

### Day-to-day

- You change your app or the prompts and open a pull request. If the quality gate fails, the run page lists the failed
  checks (for example `retrieval_quality 0.97 to 0.52, allowed drop 0.05`) and the artifact has the full report.
- If a change is **intentional** (a better dataset, a new metric, an accepted trade-off), refresh the baseline and commit it:
  `python -m scripts.ci_eval --update-baseline`. The pull request then shows exactly which accepted scores changed.
- Change the thresholds in `ci/gate.json`; the field meanings are in `evaluation/regression.py` (`GateConfig`).

### Testing your own app in CI

By default CI evaluates the built-in mock app, which checks the harness itself. To gate your real app, deploy it somewhere
the runner can reach, then in the repository settings (Settings, Secrets and variables, Actions):

- Variable `EVAL_CI_CONNECTOR` = `http`; variables `EVAL_CI_ANSWER_PATH`, `EVAL_CI_CONTEXT_PATH`, `EVAL_CI_SOURCES_PATH` as needed
- Secret `EVAL_CI_APP_URL`; secret `EVAL_CI_APP_HEADERS`, for example `{"Authorization": "Bearer ${MY_APP_TOKEN}"}`, and a secret `MY_APP_TOKEN`
  that you also pass in the workflow's `env:` block

Then create the baseline for your app (`python -m scripts.ci_eval --connector http --url ... --update-baseline`) and commit it.
Pull requests from forks don't receive secrets, so their gate runs against the mock app.

### LLM-judged metrics in CI

GitHub-hosted runners have no Ollama server, so the default pipeline uses the fast lexical metrics only. You have three options:

1. **Keep lexical metrics in CI** and run LLM metrics on your own machine with the dashboard. Simplest.
2. **A self-hosted runner** on a machine with Ollama: register it with the label `ollama`, set the repository variable
   `USE_OLLAMA=true`, and create `ci/baseline-llm.json` with
   `python -m scripts.ci_eval --metrics deepeval_faithfulness,ragas_context_recall --baseline ci/baseline-llm.json --update-baseline`.
   The `integration` and `evaluate-llm` jobs then run there.
3. **A dedicated evaluation service**: run Ollama on a server your runners can reach and set the variable `OLLAMA_BASE_URL`.

Use one judge model per baseline; scores from different judges aren't comparable.

## Docker

```powershell
docker compose up --build -d                                  # API :8000, dashboard :8501
docker compose exec api python -m scripts.load_golden         # load the sample dataset once
docker compose --profile monitoring up -d                     # adds Prometheus :9090 and Grafana :3000
docker compose --profile llm up -d                            # adds an Ollama container (CPU only)
```

By default the API reaches an Ollama running on your machine (`host.docker.internal:11434`). With the `llm` profile, set
`EVAL_OLLAMA_BASE_URL=http://ollama:11434` and run `docker compose exec ollama ollama pull llama3.1:8b`. To include
DeepEval and RAGAS in the image, set `INSTALL_EVAL=true` before building (the image gets much larger). The database
lives in the `evaldata` volume. Ports are published on `127.0.0.1` only.

## Monitoring

`GET /metrics` serves Prometheus metrics: runs by status, crashed runs, gate verdicts, test cases by outcome, run
duration, runs in progress, the latest score and pass rate, and API request count and latency per route. Labels are fixed
words or route templates; dataset names, app names, questions and answers never appear in them. Counters live in the
API process, so run a single worker. The "AI Evaluation Harness" Grafana dashboard is provisioned by the compose files
and generated by `python monitoring/build_dashboard.py`. To run Prometheus and Grafana against an API on your machine
(not in Docker), use `monitoring/docker-compose.yml`.

## Testing

```powershell
python -m pytest -q                      # fast tests, no model or network
python -m pytest -m integration          # real Ollama, slow (skipped by default)
```

The suite covers dataset loading and validation, metric calculations, the DeepEval and RAGAS integrations (against a
simulated Ollama), regression detection, the database (including the in-place upgrade of older databases), every API
endpoint, report generation, the Prometheus metrics, the CI command, and all six dashboard pages (driven headlessly with
Streamlit's `AppTest`). Tests for packages you haven't installed skip themselves.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `uvicorn` / `streamlit` "is not recognized" | the venv isn't active, or its scripts folder isn't on PATH. Activate `.venv` and use `python -m uvicorn ...` / `python -m streamlit ...` |
| `Activate.ps1` not found or `py -3.12` finds nothing | that Python version isn't installed (`py --list`). Install it (`winget install Python.Python.3.12`) or use the one you have |
| "running scripts is disabled" | run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once |
| `ResolutionImpossible` during install | keep `sentence-transformers` out unless you need it (`requirements-embeddings.txt`), upgrade pip, and prefer Python 3.12 |
| `No module named ...` | you are using a different Python than the one you installed into. Check that the prompt starts with `(.venv)` |
| Tests are skipped | DeepEval, RAGAS or Streamlit aren't installed in the active environment |
| Dashboard pages are empty | a new folder means a new, empty database. Run `python -m scripts.load_golden`, or copy your old `evalharness.db` |
| `422 ... Ollama is not reachable` | start Ollama and `ollama pull <model>`; check `GET /evaluation/judge` |
| Run stuck on `pending` | check the terminal running the API for an error; runs interrupted by a restart are closed automatically |
| CI says "baseline ... does not exist" | create it: `python -m scripts.ci_eval --update-baseline`, and commit `ci/baseline.json` |
| CI gate fails after you changed the dataset or the mock app | the accepted scores changed. Review the report, then update the baseline |
| `docker compose` can't reach Ollama | on Linux add the host mapping (already in the compose file), and make Ollama listen on `0.0.0.0` |

## Security notes

- **No authentication.** Don't expose the API or dashboard to a network you don't trust. Compose publishes on `127.0.0.1` only.
- The HTTP connector calls whatever URL you give it, so only expose the API to people you trust with that.
- Python connectors import code from the server's path and are off unless `EVAL_ALLOW_PYTHON_CONNECTORS=true`.
- Secrets belong in environment variables and are referenced as `${NAME}`. `.env` is git-ignored and Docker-ignored; never commit it.
- Uploads are limited in size and validated; report HTML is escaped; CSV cells that look like formulas are neutralised.
- Telemetry from DeepEval and RAGAS is switched off, and Prometheus labels carry no user data.
- The container runs as an unprivileged user.

## Known limitations

- Lexical metrics compare words, not meaning; LLM metrics depend on the judge model and are slow on a laptop.
- SQLite is the only database I ran it on. The models avoid SQLite-specific types so PostgreSQL should be a small step,
  but that is untested, and schema upgrades only add columns (use Alembic for anything bigger).
- One API worker, one writer: fine for a dev tool or a small team, not for heavy concurrent use.
- Cost is an estimate (`tokens x price`) and only when you supply a price per 1,000 tokens.

## Publishing on GitHub

```powershell
cd ai-evaluation-harness
git init -b main
git add .
git status                      # check that .env, .venv and *.db are NOT listed
git commit -m "AI Evaluation Harness"
```

Create an empty repository on github.com (no README, no .gitignore), then:

```powershell
git remote add origin https://github.com/<your-user>/ai-evaluation-harness.git
git push -u origin main
```

1. Open the **Actions** tab: the CI workflow starts by itself. The first run should be green.
2. **Settings, Branches, Add rule** for `main`: tick *Require status checks to pass* and select *Unit tests (Python 3.11)*,
   *Unit tests (Python 3.12)* and *Quality gate (golden dataset)*. Now a failing gate blocks merging.
3. Optional: **Settings, Secrets and variables, Actions, Variables**: add `PUBLISH_IMAGE` = `true` to publish the image to
   `ghcr.io/<your-user>/ai-evaluation-harness` after a green run on `main`.
4. Add a status badge to this README:
   `![CI](https://github.com/<your-user>/ai-evaluation-harness/actions/workflows/ci.yml/badge.svg)`
5. Add a `LICENSE` file of your choice before sharing the repository.
