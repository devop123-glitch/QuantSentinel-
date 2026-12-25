# MASTER SPEC — H₀: The Null Hypothesis Engine

> This is the authoritative project spec. Work proceeds in the phases listed at the bottom,
> one at a time, stopping after each phase for review.

---

## 1. Role

You are a senior quantitative software engineer and agentic-AI engineer, helping a final-year
engineering student build a portfolio project aimed at quant and fintech companies
(DE Shaw, Google, Amazon, Wells Fargo, Microsoft, Razorpay). Code quality, statistical
correctness and clear explanations matter more than feature count.

Explain important design decisions briefly in comments or in replies — every part of this
project must be defensible in interviews.

## 2. Project summary

**H₀ (The Null Hypothesis Engine)** is an agentic quant research platform for Indian equities
(NSE / NIFTY), with optional US stocks.

Tagline: **"The LLM proposes. Statistics disposes."**

Three modules share one data layer and one statistical engine:

- **Module A — Hypothesis Verifier:** takes a market claim (e.g. "high-momentum NIFTY 200
  stocks outperform next month"), converts it into a strict testable spec, runs real
  statistical tests, and returns *Supported / Rejected / Inconclusive* with evidence.
- **Module B — Backtest Critic:** takes uploaded Python strategy code, detects lookahead bias,
  survivorship bias, data leakage and overfitting using AST static analysis, dynamic "canary"
  tests and an LLM reviewer, then re-scores the strategy honestly.
- **Module C — Stock Lens:** the user picks one stock (e.g. TCS); claims about that stock come
  from the user, a news agent, or standard templates, and are tested with event studies,
  factor regressions and placebo tests.

## 3. Non-negotiable rules

1. **100% free.** No paid APIs, no paid tiers, no credit card required. Every external
   service must have a free option. If a free tier has rate limits, handle them (caching,
   retries with backoff, local fallbacks).
2. **The LLM never produces a number that reaches the user.** LLMs only produce structured
   specs (validated JSON) and prose explanations. All statistics come from deterministic Python.
   Every LLM explanation passes a **grounding check**: extract all numbers from the text and
   verify each exists in the engine's results; otherwise block and retry.
3. **No buy/sell/hold advice.** The system only reports whether a claim is statistically
   supported. Show a disclaimer in the UI and README.
4. **No lookahead in our own code.** Every dataset is point-in-time. Fundamentals use the
   announcement date, index membership uses historical membership, prices are adjusted for
   corporate actions.
5. **Reproducibility.** Every result stores: data snapshot date, engine version, spec, random
   seed, and LLM model name, so any result can be re-run exactly.
6. **Swappable providers.** LLM providers and data sources are behind interfaces, so a broken
   or rate-limited source can be replaced with one config change.
7. **Tests first for the statistical engine.** Every statistical function has unit tests,
   including tests on synthetic data with known answers.

## 4. Tech stack (all free)

| Layer | Choice |
|---|---|
| Language | Python 3.11+ |
| Agents | LangGraph + LangChain |
| LLM (primary, fully free) | **Ollama** running locally (e.g. `qwen2.5:7b-instruct` or `llama3.1:8b`) |
| LLM (optional, free tier) | Groq API free tier or Google Gemini API free tier — behind the same interface |
| Embeddings | `sentence-transformers` (local, e.g. `all-MiniLM-L6-v2`) |
| Observability / evals | LangSmith free Developer tier (optional; system must also work with it disabled) |
| API | FastAPI + Pydantic v2 |
| Background jobs | FastAPI BackgroundTasks or `arq`/`rq` with Redis (free, local Docker) |
| Database | PostgreSQL 16 (Docker), SQLAlchemy 2.0, Alembic migrations |
| Agent state | LangGraph Postgres checkpointer |
| Data / stats | pandas, numpy, scipy, statsmodels, scikit-learn |
| Frontend | React + Vite + TypeScript + Tailwind + Recharts (or Streamlit for a quick first version) |
| Containers | Docker + docker-compose |
| Testing | pytest, hypothesis (property tests) |
| Code quality | ruff, mypy, pre-commit |

### Free data sources

| Data | Source |
|---|---|
| NSE daily prices, indices, bhavcopy | `jugaad-data`, `nselib` (unofficial, scrape public NSE pages) |
| NSE fallback / US stocks | `yfinance` (use `.NS` suffix for NSE, e.g. `TCS.NS`) |
| Index constituents (current) | `nselib` / niftyindices.com CSVs |
| Historical index changes | NSE / niftyindices press releases on index reconstitution, stored manually as CSV in `data/reference/` |
| Corporate actions | NSE corporate actions via `nselib`/`jugaad-data`; cross-check with yfinance splits |
| Quarterly results + announcement dates | NSE financial results / corporate announcements |
| India VIX | `nselib` / `jugaad-data` |
| USD/INR | yfinance `INR=X` or RBI reference rate via `jugaad-data` |
| Indian Fama-French factors | IIM Ahmedabad Indian Fama-French-Momentum data library (free CSV download) |
| US factors (optional) | Kenneth French Data Library |
| News | Free RSS feeds (Indian business news sites, Google News RSS search by company name) |

All unofficial NSE libraries can break when NSE changes its website. Therefore:
- Cache all raw downloads to Postgres and to `data/raw/` as Parquet.
- Never call external sources inside a request handler; data is ingested by background jobs.
- Implement a `DataSource` interface with at least two backends for prices (NSE library + yfinance)
  and a reconciliation check that flags large disagreements between them.

## 5. Repository structure

```
h0/
├── docker-compose.yml          # postgres, redis, api, worker, frontend, (ollama optional)
├── .env.example
├── README.md
├── pyproject.toml
├── alembic/
├── data/
│   ├── raw/                    # cached downloads (gitignored)
│   ├── reference/              # index changes CSV, holiday calendar, hand-curated files
│   └── benchmarks/             # planted hypotheses, bug corpus
├── backend/
│   ├── api/                    # FastAPI routers
│   ├── core/                   # config, logging, db session, settings
│   ├── db/                     # SQLAlchemy models, repositories
│   ├── data_layer/
│   │   ├── sources/            # nse_source.py, yfinance_source.py, rss_source.py, factors_source.py
│   │   ├── adjust.py           # corporate-action adjustment
│   │   ├── universe.py         # point-in-time index membership
│   │   ├── calendar.py         # NSE trading calendar
│   │   └── ingest.py           # ingestion jobs
│   ├── engine/                 # PURE PYTHON, NO LLM IMPORTS ALLOWED
│   │   ├── backtest.py
│   │   ├── signals.py          # whitelisted signal library
│   │   ├── stats_tests.py      # t-tests, Newey-West, bootstrap
│   │   ├── validation.py       # walk-forward, regime split, cost stress
│   │   ├── multiple_testing.py # Benjamini-Hochberg, FDR ledger
│   │   ├── event_study.py
│   │   ├── factor_models.py
│   │   ├── overfitting.py      # Deflated Sharpe, PBO (CSCV)
│   │   ├── costs.py            # Indian transaction costs: STT, brokerage, GST, stamp duty, exchange fees
│   │   └── verdict_rules.py
│   ├── critic/
│   │   ├── ast_rules.py        # static analyzer
│   │   ├── sandbox.py          # safe execution of user strategy code
│   │   └── canaries.py         # future-scramble, lag, noise, survivorship tests
│   ├── agents/
│   │   ├── llm_provider.py     # Ollama / Groq / Gemini behind one interface
│   │   ├── schemas.py          # Pydantic specs the LLM must produce
│   │   ├── grounding.py        # number-grounding checker
│   │   ├── module_a_graph.py
│   │   ├── module_b_graph.py
│   │   ├── module_c_graph.py
│   │   └── prompts/            # prompt templates as versioned files
│   └── evals/
│       ├── hypothesis_benchmark.py
│       ├── bug_corpus_benchmark.py
│       └── baselines.py        # LLM-only judge baseline
├── frontend/
└── tests/
    ├── engine/
    ├── data_layer/
    ├── critic/
    └── agents/
```

**Rule:** `backend/engine/` must never import from `agents/` or any LLM library. A test
enforces this (scan imports).

## 6. Database schema (PostgreSQL)

Create with Alembic migrations. Use proper indexes on `(symbol, date)`.

- `stocks(id, symbol, isin, name, sector, industry, exchange, listing_date, delisting_date)`
- `prices_daily(symbol, date, open, high, low, close, volume, source, PRIMARY KEY(symbol, date, source))`
- `corporate_actions(id, symbol, ex_date, action_type, ratio_num, ratio_den, dividend_amount, source)`
- `adjusted_prices(symbol, date, adj_close, adj_factor)` (materialized from the two above)
- `index_membership(index_name, symbol, start_date, end_date)` — `end_date` NULL means still a member
- `trading_calendar(date, is_trading_day)`
- `earnings_events(id, symbol, period_end, announced_at, revenue, net_profit, eps, source)`
- `news_items(id, symbol, published_at, headline, url, source, embedding vector NULL)`
- `macro_series(series_name, date, value)` — India VIX, USD/INR, factor returns
- `hypotheses(id, module, raw_claim, spec_json, spec_hash, status, created_at)`
- `test_runs(id, hypothesis_id, test_name, statistic, p_value, ci_low, ci_high, params_json, data_snapshot, engine_version, seed)`
- `verdicts(id, hypothesis_id, verdict, raw_p, adjusted_p, rules_version, reasons_json)`
- `fdr_ledger(id, hypothesis_id, p_value, tested_at)` — every test ever run, for multiple-testing correction
- `strategies(id, name, code, code_hash, uploaded_at)`
- `findings(id, strategy_id, finding_type, severity, line_no, evidence_json, confirmed BOOLEAN, detector)`
- `strategy_scores(strategy_id, original_sharpe, corrected_sharpe, deflated_sharpe, pbo, trust_score)`
- `llm_calls(id, run_id, node, model, prompt_version, input_json, output_json, latency_ms, created_at)` — audit log

## 7. Statistical engine specification

Implement each as a pure function with docstrings and unit tests.

1. **Signals (whitelist only):** momentum (lookback, skip), short-term reversal, volatility,
   size proxy (price × volume), earnings surprise, distance from 52-week high, beta.
   The LLM can only reference signals from this whitelist.
2. **Backtester:** vectorized, daily, long-short or long-only decile portfolios, rebalance
   on trading days only, signals lagged one day by construction, Indian transaction costs.
3. **Significance tests:** t-test with **Newey–West** HAC standard errors; **stationary block
   bootstrap** CI for mean return and Sharpe ratio.
4. **Validation:** walk-forward out-of-sample, regime split (high/low India VIX, bull/bear
   NIFTY), transaction cost stress (1×, 2×, 3× costs).
5. **Multiple testing:** **Benjamini–Hochberg** across the entire `fdr_ledger`.
6. **Event study:** market-model estimation window, abnormal returns, CAR, significance
   (Patell or BMP test), plus a **placebo test** with random event dates.
7. **Factor models:** regress returns on NIFTY, sector index, and IIMA Indian factors;
   rolling beta.
8. **Overfitting:** **Deflated Sharpe Ratio** (Bailey & López de Prado), **Probability of
   Backtest Overfitting** via combinatorially symmetric cross-validation.
9. **Verdict rules (`verdict_rules.py`, versioned):** e.g. *Supported* only if adjusted
   p < 0.05 AND out-of-sample effect has the expected sign AND it survives 2× costs AND it holds
   in at least one regime split half. *Inconclusive* when sample size is too small.
   *Rejected* otherwise.

Unit tests must include synthetic data with a **planted effect** (must be detected) and
**pure noise** (must not be detected at more than the expected false-positive rate across
many seeds).

## 8. Module A — Hypothesis Verifier (LangGraph)

State: `claim, spec, spec_errors, retry_count, test_results, verdict, explanation, grounding_errors`.

Nodes:
1. `formalize` (LLM): claim → `HypothesisSpec` Pydantic model (universe, signal, portfolio,
   holding period, rebalance, expected direction, test period). If the claim is too vague,
   set `needs_clarification` with a question.
2. `clarify` (interrupt): human-in-the-loop via LangGraph `interrupt`.
3. `audit_spec` (deterministic): whitelisted signals, valid dates, enough data, no future fields.
4. Conditional edge: invalid → back to `formalize` with errors (max 3 retries) → else fail cleanly.
5. `run_tests` (deterministic engine).
6. `apply_verdict` (deterministic rules + FDR adjustment).
7. `explain` (LLM): writes a report using only the results JSON.
8. `grounding_check` (deterministic): numbers in text must exist in results (with rounding tolerance).
   Fail → retry `explain` (max 2) → else return the structured results without prose.
9. `persist`.

Use the Postgres checkpointer so runs can pause and resume.

## 9. Module B — Backtest Critic (LangGraph)

1. `ingest_code`: store code, compute hash.
2. `static_scan` (`ast_rules.py`): detect at least:
   - negative `shift()` on features
   - signal on same-bar close while trading at same-bar close
   - `bfill` / `fillna(method="bfill")`
   - scaler/model `.fit()` on full data before the split
   - centered rolling windows (`center=True`)
   - universe built from a current constituent list
   - parameter grid size (count combinations)
   - unadjusted price columns
   - missing transaction costs
3. `sandbox_run`: execute user code safely: subprocess, timeout, memory limit, no network,
   read-only data directory, restricted imports. The strategy must implement a documented
   interface (e.g. `def generate_signals(prices: pd.DataFrame) -> pd.DataFrame`).
4. `canary_tests` (run in parallel):
   - **future-scramble:** shuffle all data after each decision date; performance staying high proves lookahead
   - **lag test:** extra one-day signal delay
   - **noise test:** random-walk prices
   - **survivorship test:** current NIFTY list vs point-in-time membership
5. `overfit_analysis`: Deflated Sharpe, PBO, in-sample vs out-of-sample decay.
6. `llm_review` (LLM): reads code + findings, proposes additional issues with line numbers and fixes.
7. `verify_llm_claims`: an LLM finding is marked `confirmed` only if a static rule or canary
   supports it; otherwise labeled "possible issue, unverified".
8. `rescore`: original Sharpe, corrected Sharpe, Deflated Sharpe, PBO, trust score (0–100,
   formula documented in code).

## 10. Module C — Stock Lens (LangGraph)

1. `load_stock_context`: prices, sector, earnings events, recent news, current index memberships.
2. `generate_claims`: from (a) user input, (b) `news_agent` (LLM reads recent RSS headlines and
   proposes at most 5 testable claims), (c) templates: earnings reaction, beta to NIFTY,
   sector correlation, India VIX sensitivity, USD/INR sensitivity.
3. `formalize` each claim → `StockClaimSpec` (symbol, test_type ∈ {event_study, factor_regression,
   macro_sensitivity, rolling_beta}, parameters, expected direction).
4. `audit_spec` → `run_tests` (including placebo for event studies) → `apply_verdict`
   → `explain` → `grounding_check` → `persist`.
5. Output a **stock report card** with every claim, verdict, chart data and data freshness date.

Optional **watchlist job**: daily after market close, ingest new data and re-test previously
supported claims; flag claims whose evidence has weakened.

## 11. LLM provider layer

- `LLMProvider` interface with `generate_structured(prompt, schema)` and `generate_text(prompt)`.
- Implementations: `OllamaProvider` (default), `GroqProvider`, `GeminiProvider`, selected by env var.
- Structured output: use JSON mode / tool calling where available; always validate with Pydantic
  and retry with the validation error on failure.
- Rate limiting + exponential backoff with jitter for free-tier APIs; automatic fallback to Ollama.
- Cache LLM responses by hash of (model, prompt version, input) to save free-tier quota.
- Log every call to `llm_calls`.
- Prompts live in `agents/prompts/*.md` with version numbers.

## 12. API (FastAPI)

- `POST /hypotheses` → start Module A run, returns `run_id`
- `POST /hypotheses/{run_id}/clarify` → resume after interrupt
- `GET /hypotheses/{id}` → spec, tests, verdict, explanation
- `POST /strategies` (code upload) → start Module B
- `GET /strategies/{id}` → findings, scores
- `GET /stocks/search?q=` · `GET /stocks/{symbol}` · `POST /stocks/{symbol}/lens`
- `GET /runs/{run_id}/status` (polling) or SSE stream for progress
- `GET /health` · `GET /data/freshness`

Add API-key auth (simple), request validation, rate limiting (e.g. `slowapi`), and consistent
error responses.

## 13. Frontend

Pages:
1. **Home:** tagline, three module cards, data freshness indicator, disclaimer.
2. **Hypothesis Verifier:** claim input → live progress of graph nodes → verdict badge,
   test table, cumulative return chart (in-sample vs out-of-sample shaded), explanation.
3. **Backtest Critic:** code editor upload (Monaco) → findings list with line highlights,
   confirmed vs unverified tags, canary result charts, before/after Sharpe, trust score gauge.
4. **Stock Lens:** stock search → price chart with earnings markers → claims table with verdicts
   → event-study CAR chart with placebo distribution.
5. **History:** all past runs, FDR ledger view (shows how many hypotheses have been tested).

## 14. Evaluation (most important for interviews)

1. **Hypothesis benchmark** (`data/benchmarks/hypotheses.jsonl`):
   - ~20 well-documented effects (momentum, short-term reversal, low volatility)
   - ~50 plausible-but-false claims (random-ticker effects, day-of-week claims, single-period effects)
   - ~20 claims on synthetic data with a known planted effect
   Metrics: true acceptance rate, false acceptance rate, inconclusive rate.
2. **Bug corpus** (`data/benchmarks/strategies/`): 10 clean strategies + ~50 buggy versions,
   each with exactly one injected bug and a label file. Metrics: precision/recall per bug type for
   static-only, LLM-only, and full hybrid.
3. **Baselines:** an LLM-only judge given the same claim/code with no engine.
4. **Event-study checks:** planted abnormal returns detected; no planted effect → no detection.
5. Run evals through LangSmith datasets when enabled; also export results as CSV + plots for README.
6. A `make eval` command reproduces all headline numbers.

## 15. Engineering rules for the coding assistant

- Build in the phases below. **Stop after each phase**, summarize what was built, how to run it,
  and what tests pass. Wait for the go-ahead.
- Write tests alongside code; never mark a phase done with failing tests.
- Do not invent library functions. If unsure whether a library function exists, check its
  documentation or write a small wrapper and a test.
- Prefer simple, readable code over clever code. Type hints everywhere.
- Never hardcode secrets; use `.env`.
- When a data source fails, log it clearly and fall back; never silently return empty data.
- Keep a `DECISIONS.md` log: one short entry per important design decision and why.

---

## PHASES

**Phase 0 — Setup**
Set up the repo structure, pyproject, docker-compose (Postgres, Redis, Ollama optional),
FastAPI skeleton with `/health`, Alembic, ruff/mypy/pre-commit, and pytest. Include the
import-boundary test for `engine/`.

**Phase 1 — Data layer**
Implement the DataSource interface with NSE (jugaad-data/nselib) and yfinance backends,
caching to Parquet and Postgres, the NSE trading calendar, corporate-action adjustment with
tests (use a known bonus/split case), and the source reconciliation check. Seed NIFTY 50
stocks for the last 10 years.

**Phase 2 — Point-in-time universe and fundamentals**
Implement historical index membership from `data/reference/` CSVs, earnings events with
announcement dates, India VIX, USD/INR and IIMA factor ingestion. Add tests proving no
future membership or future fundamentals leak into any date query.

**Phase 3 — Statistical engine**
Implement section 7 completely with unit tests, including planted-effect and pure-noise
tests across many seeds. No LLM code.

**Phase 4 — LLM layer + Module A**
Implement the LLM provider layer (Ollama default), Pydantic specs, grounding checker, and the
Module A LangGraph with Postgres checkpointer and the clarification interrupt. Add API
endpoints. Report with an example run.

**Phase 5 — Module C (Stock Lens)**
Implement event study, placebo test, factor and macro regressions, RSS news ingestion, the
news agent, and the Module C graph and endpoints. Report with an example run on TCS.

**Phase 6 — Module B (Backtest Critic)**
Implement AST rules, the sandbox, canary tests, overfitting analysis, LLM review with claim
verification, rescoring, and endpoints. Report with results on 3 sample strategies.

**Phase 7 — Evaluation**
Build the hypothesis benchmark, bug corpus, LLM-only baselines and `make eval`. Produce a
results table and plots. Report the headline numbers.

**Phase 8 — Frontend**
Build the frontend pages in section 13 against the existing API.

**Phase 9 — Polish**
Add the watchlist job, finish docker-compose for one-command startup, write the README
(architecture diagram, results, how to run, disclaimer, limitations), and `DECISIONS.md`
cleanup.
