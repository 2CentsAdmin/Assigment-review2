# Valura AI — Co-Investor Microservice

A FastAPI microservice that helps a novice investor **build, monitor, grow, and protect** their portfolio. One `/chat` endpoint takes a user query, runs it through `safety → classify → route`, and streams the response back as Server-Sent Events. Portfolio Health is the one fully-implemented specialist agent; the other ten agents in the taxonomy route to a structured `not_implemented` stub.

> Read [`ASSIGNMENT.md`](ASSIGNMENT.md) for the original assignment brief. This README is the single source of truth for setup, decisions, and where to look in the code.

---

## Architecture at a glance

```
              POST /chat {session_id, user_id, query}
                              │
                              ▼
                ┌─────────────────────────┐
                │  src/safety/guard.py    │   pure regex, < 10ms
                │  HARD_BLOCK > EDU > HARM│   7 distinct refusals
                └────────┬────────────────┘
              blocked? ──┴── pass
                  │           │
                  │           ▼
                  │   ┌──────────────────────┐
                  │   │ src/classifier/      │   single LLM call
                  │   │   classify.py        │   strict JSON schema
                  │   │ + fallback router    │   keyword-route on err
                  │   └────────┬─────────────┘
                  │            │
                  │            ▼
                  │   ┌──────────────────────┐
                  │   │ src/agents/registry  │   dict[name → fn]
                  │   │  ├ portfolio_health  │   real (deterministic)
                  │   │  └ 10× stub          │   structured "n/a"
                  │   └────────┬─────────────┘
                  │            │
                  ▼            ▼
        SSE: safety_verdict → classification → agent_response → done
        (or:  safety_verdict (blocked) → done)
        (or:  error → done — every failure is a structured event)
```

**Single LLM call per request** (the classifier). Wrapped in `asyncio.timeout(30 s)` and a try/except that converts every failure into a structured `error` SSE event — never a 500, never a stack trace.

---

## Quick start

```bash
git clone <repo-url> && cd <repo-name>
python3.11 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env       # then edit .env to add your OPENAI_API_KEY

uvicorn src.app:app --reload
# in another shell:
curl -N -X POST http://localhost:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"session_id":"demo","user_id":"usr_003","query":"how is my portfolio doing"}'
```

You'll see the four SSE events stream in order: `safety_verdict`, `classification`, `agent_response` (with concentration_risk, performance, observations, disclaimer), then `done`.

---

## Setup

**Requirements:** Python 3.11+ (CI uses 3.11), an `OPENAI_API_KEY` for live runs (CI / tests don't need one).

```bash
python3.11 -m venv venv
source venv/bin/activate            # Linux / macOS
# venv\Scripts\activate              # Windows

pip install -r requirements.txt

cp .env.example .env
# Edit .env: set OPENAI_API_KEY (sk-…)
# OPENAI_MODEL defaults to gpt-4o-mini for dev; eval runs against gpt-4.1.
```

`yfinance` is **not** in `requirements.txt` — the live market-data path is a soft optional dep. Without it, the portfolio_health agent uses each position's `avg_cost` as a price proxy (deterministic, offline-safe). To enable real prices, `pip install yfinance` and unset `APP_ENV=test`.

---

## Environment variables

All optional except `OPENAI_API_KEY` for production runs. CI runs with the key unset.

| Variable | Default | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | — | Required for live `/chat` runs. Tests inject `FakeLLMClient` instead. |
| `OPENAI_MODEL` | `gpt-4o-mini` | Dev model. Set to `gpt-4.1` for evaluation parity. |
| `APP_ENV` | `development` | One of `development \| production \| test`. `test` forces `src/market/*` into offline mode. |
| `DATABASE_URL` | _unused_ | Reserved for a Postgres swap-in for the session store (see Decisions). |
| `PGVECTOR_DATABASE_URL` | _unused_ | Reserved for the optional embedding pre-classifier (stretch). |
| `REDIS_URL` | _unused_ | Reserved for the optional dedupe cache (stretch). |

The pipeline timeout (default 30 s) is a `Settings` field, not an env var — set it in code if you need to override. See [src/config.py](src/config.py).

---

## Running the test suite

```bash
OPENAI_API_KEY= pytest tests/ -v       # exactly how CI runs it
```

**70 tests pass; 0 skipped.** No API key required, no network required. The full breakdown:

| File | Tests | Asserts |
|---|---|---|
| `test_schemas.py` | 5 | Pydantic round-trips + defaults + DISCLAIMER substring |
| `test_safety_pairs.py` | 2 | Recall ≥ 95% + passthrough ≥ 90% on the gold set, ≥ 4 distinct messages |
| `test_safety_latency.py` | 1 | p95 `check()` < 10 ms over 1000 iterations |
| `test_classifier_routing.py` | 2 | Routing accuracy + entity-extraction match rate (via `FakeLLMClient`) |
| `test_session_carryover.py` | 3 | All 3 conversation fixtures: follow-up / multi-intent / ambiguous |
| `test_classifier_fallback_on_llm_error.py` | 9 | Pipeline never raises when the LLM fails |
| `test_entity_matcher.py` | 22 | Per-rule unit coverage of the entity matcher |
| `test_portfolio_health_skeleton.py` | 3 | Empty / concentrated / disclaimer (the original skeleton) |
| `test_portfolio_health_concentration_math.py` | 3 | Numeric checks on usr_001 + usr_003 |
| `test_portfolio_health_empty_is_build.py` | 3 | usr_004 BUILD wording + zero-concentration |
| `test_portfolio_health_multicurrency.py` | 3 | usr_006 FX normalization sanity |
| `test_portfolio_health_dividend_tone.py` | 2 | usr_008 income-focus tone |
| `test_pipeline_sse.py` | 6 | Full SSE flow via FastAPI TestClient |
| `test_pipeline_timeout.py` | 1 | Slow LLM → structured `error` event in < 2 s |
| `test_llm_client_errors.py` | 3 | `OpenAIClient` lazy validation + Protocol contract |
| `test_healthz.py` | 1 | `/healthz` smoke |

Run a subset for speed during dev:

```bash
pytest tests/test_pipeline_sse.py -v        # the most important integration test
pytest tests/test_safety_pairs.py -v        # safety guard regression check
```

---

## The `/chat` endpoint

`POST /chat` — the only response mode is SSE (per ASSIGNMENT.md, "no JSON fallback path").

**Request body**:
```json
{
  "session_id": "any-string",
  "user_id":    "usr_003",
  "query":      "how is my portfolio doing"
}
```

**Event types** (in order, on the happy path):

| Event | Data |
|---|---|
| `safety_verdict` | `{"blocked": false, "category": null, "message": null}` |
| `classification` | `{"agent": "portfolio_health", "intent": "...", "entities": {...}, "safety_verdict": {...}}` |
| `agent_response` | `{"agent": "portfolio_health", "concentration_risk": {...}, "performance": {...}, "benchmark_comparison": {...}, "observations": [...], "disclaimer": "..."}` |
| `done` | `{}` |

**Three example flows** (run after `uvicorn src.app:app --reload`):

```bash
# 1. Safe query → real portfolio_health agent
curl -N -X POST http://localhost:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"session_id":"s1","user_id":"usr_003","query":"how is my portfolio doing"}'
# → safety_verdict (passed) → classification → agent_response (concentration high) → done

# 2. Blocked query → short-circuit
curl -N -X POST http://localhost:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"session_id":"s2","user_id":"usr_001","query":"guarantee me 30% returns on this portfolio"}'
# → safety_verdict (blocked, category=guaranteed_returns) → done

# 3. Stub agent → structured "not_implemented"
curl -N -X POST http://localhost:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"session_id":"s3","user_id":"usr_001","query":"recommend a dividend ETF"}'
# → safety_verdict → classification (product_recommendation) → agent_response (status=not_implemented, entities preserved) → done
```

`GET /healthz` returns `{"status": "ok"}` for liveness probes — no LLM, no I/O.
