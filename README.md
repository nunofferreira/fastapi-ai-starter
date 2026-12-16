# fastapi-ai-starter

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)
![Type checked: mypy --strict](https://img.shields.io/badge/mypy-strict-2a6db2.svg)
![Lint: ruff](https://img.shields.io/badge/lint-ruff-d7ff64.svg)

A production-ready FastAPI template for backend and AI platform engineers who ship services
with LLM integrations. It gives you the boring-but-critical parts out of the box:

- **Structured LLM output**: every model response is validated against a Pydantic v2 model
  with `extra="forbid"`, so hallucinated keys and wrong types never reach your callers.
- **Resilient LLM client**: shared `httpx.AsyncClient`, bounded connect/read timeouts, and
  bounded retries with full jitter on `429`/`5xx` that honour `Retry-After`.
- **Cost and usage accounting**: tokens, latency and estimated USD cost are written to a
  `request_audit_log` table for every request, including failed ones, and exposed through a
  paginated usage API.
- **API keys and rate limiting**: constant-time API key checks (`X-API-Key` or
  `Authorization: Bearer`) and a per-key sliding-window rate limiter.
- **Observability**: JSON logs with request and trace correlation, plus OpenTelemetry traces
  that follow the [GenAI semantic conventions](https://opentelemetry.io/docs/specs/semconv/gen-ai/).
- **Zero external services for development**: SQLite via `aiosqlite` and an offline,
  deterministic fake LLM. Switch `DATABASE_URL` to PostgreSQL and `asyncpg` is used instead.

Python 3.12+, managed with [uv](https://docs.astral.sh/uv/); linted with ruff, type-checked
with `mypy --strict`, tested with pytest and pytest-asyncio.

## Quickstart (3 commands)

With [uv](https://docs.astral.sh/uv/getting-started/installation/) installed, from the
repository root:

```bash
cp .env.example .env                                  # SQLite + offline fake LLM, no API key needed
uv run alembic upgrade head                           # create the database schema
uv run uvicorn app.main:create_app --factory --reload # serve on http://localhost:8000
```

`uv run` creates the virtual environment and installs the locked dependencies on first use.
Open <http://localhost:8000/docs> for the interactive API docs, or call the API directly:

```bash
curl -s http://localhost:8000/v1/completions \
  -H "X-API-Key: local-dev-key-change-me" \
  -H "Content-Type: application/json" \
  -d '{"prompt": "What is FastAPI?"}'
```

```json
{
  "request_id": "5b0f3c0e8a3d4c7b9f1e2d6a4c8b7e10",
  "model": "gpt-6-luna",
  "output": {
    "answer": "Echo: What is FastAPI?",
    "confidence": 1.0,
    "key_points": ["Echo: What is FastAPI?"]
  },
  "usage": {
    "input_tokens": 67,
    "output_tokens": 25,
    "total_tokens": 92,
    "estimated_cost_usd": "0.000019200"
  },
  "latency_ms": 1
}
```

The fake provider echoes your prompt in a schema-valid answer. To call a real model, set
`LLM_PROVIDER=openai` and `LLM_API_KEY` in `.env` and restart.

To run the full stack (API + PostgreSQL 17) in containers instead:

```bash
cp .env.example .env
docker compose up --build   # runs migrations, then serves on http://localhost:8000
```

## Architecture

```mermaid
flowchart LR
    client(["API client"])

    subgraph service["FastAPI application (uvicorn)"]
        direction TB
        mw["RequestContextMiddleware<br/>X-Request-ID, JSON access log"]
        sec["core/security.py<br/>constant-time API keys, sliding-window limiter"]
        routes["api/v1 routers<br/>/v1/completions, /v1/usage, /healthz, /readyz"]
        llm["services/llm.py: LLMService<br/>Pydantic validation, tokens, cost"]
        usage["services/usage.py<br/>audit writes, usage aggregation"]
        mw --> sec --> routes
        routes --> llm
        routes --> usage
    end

    client -->|"X-API-Key or Bearer token"| mw
    llm -->|"shared httpx.AsyncClient<br/>timeouts, retries with jitter"| provider[("OpenAI-compatible<br/>Chat Completions API")]
    usage --> db[("SQLite via aiosqlite<br/>or PostgreSQL via asyncpg")]
    llm -.->|"gen_ai.* client spans"| otel[["OpenTelemetry exporter<br/>OTLP or console"]]
    routes -.->|"HTTP server spans"| otel
    mw -.->|"JSON logs"| stdout[["stdout"]]
```

What happens on `POST /v1/completions`:

1. `RequestContextMiddleware` reuses a valid incoming `X-Request-ID` or generates one, and
   binds it to every log line written during the request.
2. FastAPI's native OpenTelemetry instrumentation opens an HTTP server span using the app's
   tracer provider (W3C `traceparent` headers are honoured).
3. The API key is checked against SHA-256 digests of the configured keys in constant time,
   then one request is spent from the key's sliding-window budget (`429` when exhausted).
4. The body is validated (`extra="forbid"`, size and length limits) and the model is checked
   against the allowlist.
5. `LLMService` asks the provider for JSON matching the `StructuredAnswer` schema inside a
   `chat {model}` GenAI span, validates the output with Pydantic, and prices the tokens.
6. A `request_audit_log` row records the outcome, tokens, latency and cost, also when the call
   fails or the output is invalid.

The lifespan in [`src/app/main.py`](src/app/main.py) opens and closes the shared
`httpx.AsyncClient`, the SQLAlchemy engine and the OpenTelemetry span export (flushing
buffered spans on shutdown).

## API

| Method | Path | Auth | Description |
| --- | --- | --- | --- |
| `GET` | `/healthz` | none | Liveness: the process is up. Never touches dependencies. |
| `GET` | `/readyz` | none | Readiness: `200` when the database answers `SELECT 1` within `READINESS_TIMEOUT_SECONDS`, else `503`. |
| `POST` | `/v1/completions` | API key, rate limited | Structured completion, audited with tokens, latency and cost. |
| `GET` | `/v1/usage` | API key | Usage and cost totals plus a page of audit records for the caller's key. |

Send the key as `X-API-Key: <key>` or `Authorization: Bearer <key>`.

### `POST /v1/completions`

| Field | Type | Default | Notes |
| --- | --- | --- | --- |
| `prompt` | string | required | 1 to 32,000 characters. |
| `system_prompt` | string | `null` | Extra instructions added after the built-in system prompt (max 8,000). |
| `model` | string | `LLM_MODEL` | Must be the default model or a key of `LLM_PRICING`. |
| `temperature` | number | omitted | 0 to 2. Omitted by default because reasoning models reject it. |
| `max_output_tokens` | integer | `2048` | 1 to 32,768, including reasoning tokens. |

Unknown fields are rejected. Responses carry `RateLimit-Limit`, `RateLimit-Remaining` and
`RateLimit-Reset` headers, and every response echoes `X-Request-ID`.

| Status | Meaning |
| --- | --- |
| `401` | Missing or invalid API key (`WWW-Authenticate: Bearer`). |
| `413` | Body larger than `MAX_REQUEST_BODY_BYTES`. |
| `422` | Invalid body or model not allowed. |
| `429` | Rate limit exceeded; see `Retry-After`. |
| `502` | The provider failed, or its output failed schema validation (tokens are still audited). |
| `503` | The provider kept rate limiting this service after all retries. |
| `504` | The provider did not respond within the timeout after all retries. |

### `GET /v1/usage`

Query parameters: `start` and `end` (ISO 8601 with a timezone; `start` inclusive, `end`
exclusive), `model`, `limit` (1 to 200, default 50) and `offset`. Unknown parameters are
rejected. Use `Z` for UTC or URL-encode `+` offsets.

```json
{
  "summary": {
    "requests": 2, "failed_requests": 0, "input_tokens": 144, "output_tokens": 66,
    "estimated_cost_usd": "0.000047400",
    "by_model": [{"model": "gpt-6-luna", "requests": 2, "failed_requests": 0,
                  "input_tokens": 144, "output_tokens": 66, "estimated_cost_usd": "0.000047400"}]
  },
  "items": [{"id": 2, "request_id": "6e047850e95e43a7b3d7bd00daa323c0",
             "created_at": "2026-12-12T23:39:55.933140Z", "endpoint": "/v1/completions",
             "provider": "fake", "model": "gpt-6-luna", "status": "success", "error_type": null,
             "input_tokens": 72, "output_tokens": 33, "latency_ms": 0,
             "estimated_cost_usd": "0.000023700"}],
  "total": 2, "limit": 1, "offset": 0, "next_offset": 1
}
```

Each API key only ever sees its own usage. Money is returned as fixed-point decimal strings
and stored as integer nano-dollars, so totals are exact on both SQLite and PostgreSQL.

## Configuration

Settings are read from environment variables (case-insensitive) and an optional `.env` file by
[`src/app/core/config.py`](src/app/core/config.py). Empty values count as unset.

| Variable | Default | Description |
| --- | --- | --- |
| `APP_NAME` | `fastapi-ai-starter` | Service name used in the docs, the outbound `User-Agent` and the default `service.name`. |
| `ENVIRONMENT` | `local` | `local`, `test`, `staging` or `production`. Production requires `API_KEYS`, rejects `LLM_PROVIDER=fake` and disables `/docs` and `/openapi.json`. |
| `LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR` or `CRITICAL`. |
| `MAX_REQUEST_BODY_BYTES` | `262144` | Larger request bodies are rejected with `413`. |
| `DATABASE_URL` | `sqlite+aiosqlite:///./app.db` | `sqlite+aiosqlite://...` or `postgresql+asyncpg://...`. Plain `sqlite://`, `postgres://` and `postgresql://` URLs are converted. |
| `DATABASE_ECHO` | `false` | Log every SQL statement. |
| `DATABASE_POOL_SIZE` | `5` | PostgreSQL connection pool size. |
| `DATABASE_MAX_OVERFLOW` | `10` | Extra PostgreSQL connections allowed above the pool size. |
| `READINESS_TIMEOUT_SECONDS` | `2` | Time budget for the `/readyz` database check. |
| `API_KEYS` | empty | Comma-separated API keys, at least 16 characters each. With no keys, authenticated endpoints reject every request. |
| `RATE_LIMIT_REQUESTS` | `60` | Requests per key per window on `/v1/completions`. |
| `RATE_LIMIT_WINDOW_SECONDS` | `60` | Length of the sliding window. |
| `LLM_PROVIDER` | `openai` | `openai` for any OpenAI-compatible Chat Completions API, or `fake` for the offline provider. `.env.example` sets `fake`. |
| `LLM_BASE_URL` | `https://api.openai.com/v1` | Base URL of the Chat Completions API. |
| `LLM_API_KEY` | unset | Sent as `Authorization: Bearer`; leave unset for servers that need no key. |
| `LLM_MODEL` | `gpt-6-luna` | Default model; always allowed. |
| `LLM_REASONING_EFFORT` | unset | Sent as `reasoning_effort` when set (for example `low`) to trade reasoning depth for cost and latency. |
| `LLM_CONNECT_TIMEOUT_SECONDS` | `5` | Connect timeout; also bounds request upload and connection-pool waits. |
| `LLM_READ_TIMEOUT_SECONDS` | `60` | Read timeout for each attempt. |
| `LLM_MAX_RETRIES` | `3` | Retries after the first attempt on `429`, `5xx`, timeouts and connection errors (0 to 10). |
| `LLM_RETRY_BASE_DELAY_SECONDS` | `0.5` | Base of the exponential backoff with full jitter. |
| `LLM_RETRY_MAX_DELAY_SECONDS` | `8` | Maximum wait between attempts. A longer `Retry-After` falls back to backoff. |
| `LLM_PRICING` | built-in table | JSON object replacing the price table, e.g. `{"my-model": {"input_per_million": "0.10", "output_per_million": "0.50"}}`. Its keys plus `LLM_MODEL` are the models callers may request. |
| `OTEL_SERVICE_NAME` | `APP_NAME` | `service.name` resource attribute on spans. |
| `OTEL_TRACES_EXPORTER` | `none` | `none`, `console` or `otlp`. The OTLP exporter reads the standard `OTEL_EXPORTER_OTLP_*` variables. |
| `POSTGRES_PASSWORD` | none | docker compose only: password of the bundled PostgreSQL. |
| `API_PORT` | `8000` | docker compose only: host port for the API. |

Every LLM call is bounded: at most `LLM_MAX_RETRIES + 1` attempts, each limited by the
connect and read timeouts, with at most `LLM_RETRY_MAX_DELAY_SECONDS` between attempts.

### Model prices

The default table holds OpenAI standard-tier prices for prompts up to 272K tokens, checked on
2026-12-12 against [OpenAI's pricing page](https://developers.openai.com/api/docs/pricing):

| Model | Input (USD / 1M tokens) | Output (USD / 1M tokens) |
| --- | --- | --- |
| `gpt-6.3-astra` | 8.00 | 40.00 |
| `gpt-6.2-sol` | 2.00 | 10.00 |
| `gpt-6.1-terra` | 1.00 | 5.00 |
| `gpt-6-luna` | 0.10 | 0.50 |
| `gpt-4.1-mini` | 0.40 | 1.60 |
| `gpt-4o-mini` | 0.15 | 0.60 |

Estimates use the token counts reported by the provider (reasoning tokens are billed as output)
and do not model cached-input, batch or priority discounts. When a provider omits usage, tokens
are estimated at about four characters per token. Models without a price are recorded with a
`null` cost. Prices change, so verify them and set `LLM_PRICING` for your models.

### Other OpenAI-compatible servers

Point `LLM_BASE_URL` at any server that implements Chat Completions with `json_schema`
response formats, such as vLLM, Ollama or LiteLLM, and price its models (zero for self-hosted):

```dotenv
LLM_PROVIDER=openai
LLM_BASE_URL=http://localhost:11434/v1
LLM_MODEL=llama3.3
LLM_PRICING={"llama3.3": {"input_per_million": "0", "output_per_million": "0"}}
```

## Observability

**Logs** are single-line JSON on stdout. Every line written while a request is handled carries
its `request_id`, plus `trace_id` and `span_id` when a span is active, and the middleware writes
one access line per request (health probes at `DEBUG`):

```json
{"timestamp": "2026-12-12T23:39:54.592+00:00", "level": "INFO", "logger": "app.http", "message": "POST /v1/completions 200", "http_method": "POST", "http_path": "/v1/completions", "http_status": 200, "duration_ms": 40.58, "request_id": "6c11ab9d44f64c21beebd73d03ce7498", "trace_id": "a65fa26ba26ca3b334d198c2cb899df6", "span_id": "c86511efaeec2935"}
```

**Traces** are exported when `OTEL_TRACES_EXPORTER=otlp` (or `console`). FastAPI's native
instrumentation produces the HTTP server spans; health probes are excluded. Each LLM call adds a
`chat {model}` client span with these GenAI semantic-convention attributes:

| Attribute | Example |
| --- | --- |
| `gen_ai.operation.name` | `chat` |
| `gen_ai.system` (and its successor `gen_ai.provider.name`) | `openai` |
| `gen_ai.request.model` | `gpt-6-luna` |
| `gen_ai.request.max_tokens`, `gen_ai.request.temperature` | `2048`, `0.2` |
| `gen_ai.response.model`, `gen_ai.response.id`, `gen_ai.response.finish_reasons` | `gpt-6-luna`, `chatcmpl-...`, `["stop"]` |
| `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens` | `67`, `25` |
| `error.type` (on failure) | `timeout`, `upstream_error`, `upstream_rate_limited`, `invalid_output` |

Prompt and completion text are never written to logs, spans or the database.

## Development

```bash
uv sync                       # runtime + dev dependencies from uv.lock
uv run ruff check .           # lint
uv run ruff format --check .  # formatting
uv run mypy src               # strict type checking (plain `uv run mypy` also checks tests)
uv run pytest                 # unit + integration tests
uv run pytest --cov           # with coverage
```

Tests never touch the network. Integration tests drive the real application through
`httpx.AsyncClient(transport=httpx.ASGITransport(app=app))` on a throwaway SQLite database with
a deterministic, scriptable fake LLM provider. The OpenAI-compatible client is tested against
`httpx.MockTransport`, and a migration test fails if the Alembic migrations drift from the
models.

Database migrations:

```bash
uv run alembic upgrade head                            # apply
uv run alembic revision --autogenerate -m "describe"   # generate from model changes
uv run alembic downgrade -1                            # roll back one revision
```

Migrations live inside the package (`src/app/db/migrations`) and always target `DATABASE_URL`.

CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs ruff, the format check, mypy
and pytest on Python 3.12, 3.13 and 3.14, and builds the Docker image.

## Project layout

```text
.
├── .github/workflows/ci.yml   # lint, format, mypy, tests on 3.12-3.14, Docker build
├── alembic.ini                # Alembic config; the URL comes from DATABASE_URL
├── docker-compose.yml         # API + PostgreSQL 17 + one-shot migration job
├── Dockerfile                 # multi-stage uv build, non-root runtime
├── pyproject.toml             # dependencies and ruff/mypy/pytest config (pinned by uv.lock)
├── src/app
│   ├── main.py                # create_app() factory and lifespan
│   ├── api
│   │   ├── deps.py            # lifespan-backed dependencies: settings, DB session, LLM service
│   │   └── v1
│   │       ├── completions.py # POST /v1/completions
│   │       ├── health.py      # GET /healthz, GET /readyz
│   │       ├── router.py      # mounts the /v1 routers
│   │       ├── schemas.py     # request/response models (requests use extra="forbid")
│   │       └── usage.py       # GET /v1/usage
│   ├── core
│   │   ├── config.py          # pydantic-settings configuration
│   │   ├── security.py        # API key auth and sliding-window rate limiter
│   │   └── telemetry.py       # JSON logging, request IDs, tracing setup
│   ├── db
│   │   ├── base.py            # declarative base and UTC datetime column type
│   │   ├── models.py          # RequestAuditLog
│   │   ├── session.py         # async engine and session factory
│   │   └── migrations/        # Alembic environment and revisions
│   └── services
│       ├── llm.py             # providers, retries, structured output, tokens and cost
│       └── usage.py           # audit writes and usage aggregation
└── tests
    ├── conftest.py            # app on a temporary SQLite DB with a fake LLM
    ├── support.py             # ScriptedLLMProvider and helpers
    ├── unit/                  # config, security, LLM client, logging
    └── integration/           # HTTP API, request context, migrations
```

## Extending

Add a structured endpoint by describing the output with a strict Pydantic model and passing it
to `LLMService.complete_structured`:

```python
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Sentiment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: Literal["positive", "neutral", "negative"]
    score: float = Field(ge=-1, le=1)


result = await llm.complete_structured(messages, Sentiment, max_output_tokens=256)
result.output.label  # validated, typed
result.usage, result.estimated_cost_usd
```

Record it with `app.services.usage.record_request` to include it in `/v1/usage`. The fake
provider builds schema-valid output for any such model, so new endpoints work offline too.

To add a provider, implement the `LLMProvider` protocol (a `name` and an async
`generate(request) -> ProviderResponse`) and return it from `build_llm_provider`.

## Production checklist

- Set `ENVIRONMENT=production`, generate keys with
  `python -c "import secrets; print(secrets.token_urlsafe(32))"`, and inject `API_KEYS` and
  `LLM_API_KEY` from your secret manager.
- Use PostgreSQL and run `alembic upgrade head` as a release step before rolling out new
  replicas, as the compose `migrate` service does.
- Send traces to your collector with `OTEL_TRACES_EXPORTER=otlp` and
  `OTEL_EXPORTER_OTLP_ENDPOINT`.
- Check `LLM_PRICING` against your provider's current prices.
- The rate limiter keeps state per process: with several replicas each enforces its own
  budget, so back it with a shared store such as Redis or enforce limits at the gateway.
- Terminate TLS in front of the service. The container runs as an unprivileged user
  (`uid 10001`) with read-only application code and a `HEALTHCHECK` on `/healthz`.

## Companion guides

Step-by-step guides and calculators on [DevTools Hub](https://devtools-hub-2se.pages.dev) that
pair well with this template:

- [Integration guides](https://devtools-hub-2se.pages.dev/guides): type-checked Python and
  TypeScript how-tos.
- [AI agent regression testing in CI](https://devtools-hub-2se.pages.dev/guides/ai-agent-regression-testing-ci):
  golden datasets and LLM judges to catch prompt and model drift before it ships.
- [Building and securing MCP servers in FastAPI and TypeScript](https://devtools-hub-2se.pages.dev/guides/building-and-securing-mcp-servers).
- [Deploy a LangGraph agent to Railway](https://devtools-hub-2se.pages.dev/guides/langgraph-agent-on-railway)
  behind a FastAPI HTTP API.
- [Durable LLM pipelines with Inngest](https://devtools-hub-2se.pages.dev/guides/inngest-durable-llm-pipelines):
  retries, rate limits and approvals.
- [LLM token cost estimator](https://devtools-hub-2se.pages.dev/tools/token-cost-estimator) and
  [AI workflow latency and ROI calculator](https://devtools-hub-2se.pages.dev/tools/workflow-roi).
- Comparisons: [LLM observability](https://devtools-hub-2se.pages.dev/compare/llm-observability),
  [hosting for AI backends](https://devtools-hub-2se.pages.dev/compare/ai-app-hosting) and
  [serverless Postgres](https://devtools-hub-2se.pages.dev/compare/serverless-databases).

## Related Tools & Workflow Packs

- [Interactive LLM API Cost Calculator](https://devtools-hub-2se.pages.dev/calculators/llm-api-cost) — Compare token pricing and estimate monthly inference spend across frontier and open models.
- [Vector Search for RAG Guide](https://devtools-hub-2se.pages.dev/guides/vector-search-for-rag) — Architecture patterns, chunking trade-offs, and hybrid retrieval benchmarks.
- [Backend API & SDK Prompt Pack](https://devtools-hub-2se.pages.dev/kits/backend-api-prompt-pack) — 130 schema-validated prompt workflows for FastAPI, .NET 10, OpenAPI contracts, and Fern SDK generation.
- [AI Agent & MCP Engineering Pack](https://devtools-hub-2se.pages.dev/kits/ai-agent-mcp-prompt-pack) — 100 multi-step workflows for tool hardening, eval CI, observability, and agent security.

## License

[MIT](LICENSE)
