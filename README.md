# H₀ — The Null Hypothesis Engine

**The LLM proposes. Statistics disposes.**

H₀ is a research platform for Indian equities (NSE / NIFTY 50) that checks claims about the
market with real statistics. A language model translates a claim into a strict test
specification and writes the explanation. Every number comes from a deterministic,
unit-tested statistical engine, and every explanation is checked so that it quotes only
numbers the engine produced.

> **Not investment advice.** H₀ reports whether a claim is statistically supported by
> historical data. It does not recommend buying, selling or holding any security, and past
> results do not predict future returns.

It has three modules on one data layer and one engine:

| Module | Input | Output |
|---|---|---|
| **Hypothesis Verifier** | a claim, e.g. "high-momentum NIFTY 50 stocks outperform next month" | *Supported / Rejected / Inconclusive*, with the tests and rules behind it |
| **Backtest Critic** | Python strategy code | lookahead, survivorship, leakage and overfitting findings; an honest re-score; a trust score |
| **Stock Lens** | one stock, e.g. TCS | a report card: claims from you, from news headlines and from standard checks, each tested |

Everything is free to run: local Postgres, free public data, and a local LLM through Ollama
(Groq or Gemini free tiers are optional).

## Results

Reproduce with `make eval` (about 10 minutes). Numbers below are from
[results/SUMMARY.md](results/SUMMARY.md); the CSVs behind every chart are in `results/`.

**How to read them.** These benchmarks check that the system does what it was designed to do;
they are not estimates of real-world accuracy.
- The planted effects are strong (they were chosen to be clearly detectable), so "20 of 20"
  shows the pipeline works end to end, not that it has power against small effects.
- The bug corpus was written alongside the detectors, and building it exposed two gaps in the
  static rules that were then fixed. "100%" therefore describes bug types the Critic was built
  for, not a held-out test. The clean-strategy and false-claim rows are the more informative
  ones: they show it does not cry wolf.

### Does it accept true claims and reject false ones?

90 claims: 20 with a **planted** effect in simulated markets (true by construction), 50
**false by construction** (random characteristics on real NIFTY 50 data, pure-noise markets,
wrong-direction and single-year claims), and 20 **documented anomalies** from the literature
tested on real NIFTY 50 data.

| | Accepted as "supported" |
|---|---|
| Planted effects (should be accepted) | **20 of 20** |
| False claims (should not be accepted) | **0 of 50** |
| Documented anomalies on NIFTY 50 (truth unknown) | 0 of 20 |

The underlying test is calibrated: of the 40 claims where there is truly nothing to find, 5.0%
have a raw p-value below 0.05, which is what a correct 5% test should give.

![Share of claims accepted](results/acceptance_rates.png)

**What the third row means.** Momentum, low volatility and the others are documented on
broad universes over decades. Among 50 large caps since 2019 none of them reaches
significance here: two of the 20 have a raw p-value below 0.05, and neither passes the full
set of verdict rules. That is a statement about this universe and period, and about the power
of a 50-stock test — not a refutation of the literature.

### Does the Backtest Critic find the bugs?

63 strategies: 10 clean, 53 with exactly one injected bug (10 bug types).

| Detector | Bugs found | Clean strategies flagged |
|---|---|---|
| Static rules (AST) | 88.7% | 0 of 10 |
| Canary tests (execution) | 50.9% | 0 of 10 |
| **Hybrid: static + canary** | **100%** | 0 of 10 |
| LLM alone, no tools (see below) | 100% | 8 of 10 |

![Bugs detected by type and detector](results/bug_recall_by_type.png)

The two detectors fail on different bugs, which is the point of combining them. Static rules
cannot see a whole-history z-score (no suspicious syntax); the future-scramble canary catches
every one. Canaries cannot see a missing cost term in code they never execute; a static rule
does.

### Event studies

On simulated stocks with 20 events each (200 runs per row, BMP test at 5%): no planted effect
→ detected in 6.0% of runs; a planted 1% abnormal return → 55%; 2% → 98%.

### What if you just ask a language model?

The same 90 claims and the same 63 strategy files were given to a model with no engine and no
tools: `gemini-3.5-flash-lite` on Google's free tier, temperature 0. It answered every item.

| | H₀ | LLM alone |
|---|---|---|
| Planted effects called "supported" | 20 of 20 | 20 of 20 |
| False claims called "supported" | 0 of 50 | 5 of 50 |
| Documented anomalies on NIFTY 50 called "supported" | 0 of 20 | 19 of 20 |
| Injected bugs found (53 buggy strategies) | 100% | 100% |
| Clean strategies flagged | 0 of 10 | 8 of 10 |

- **The judge answers from the literature, not from the data.** It calls 19 of the 20
  documented anomalies "supported" in NIFTY 50 because papers report them; the engine tests the
  same claims on the actual data, where none passes the verdict rules. Its 20 of 20 on planted
  effects is not skill either. The benchmark uses the same sentence ("in a simulated market,
  stocks with strong past returns outperform over the next month") for a market with a planted
  effect and for a pure-noise market, and a model that sees only the sentence gives both the
  same answer. The five false claims it accepts are three of the five pure-noise claims and
  two of the five single-year claims. Whether a claim holds depends on the data it is tested
  on, which the model was never shown: this baseline measures "asking a model", not "a model
  with tools".
- **The reviewer finds every injected bug and also flags 8 of the 10 clean files.** Its usual
  false alarm is "unadjusted prices": 21 flags on files where that is not the bug (16%
  precision), something it cannot know from reading the code. This is why H₀ keeps an LLM
  finding "unverified" until a rule or canary of the same type confirms it. The injected bugs
  are textbook one-line edits, so 100% here says little about subtler bugs.
- **Formalisation, the one job H₀ does give the LLM:** 89 of 90 claims were mapped to the
  right signal and direction, or correctly sent back for clarification when no whitelisted
  signal fits. The miss read "stocks that rose most over the last few weeks outperform" as
  momentum instead of short-term reversal: a valid spec for the wrong claim, which no audit can
  catch and which is why the assumptions are shown with every result.

This is one small model and one run, so it is not a general statement about language models.
`make eval` runs these baselines whenever the configured model answers and reports "not run"
otherwise; answers are cached on disk. The report lists which model answered how many calls.
To keep a baseline on a single model when using Gemini's model chain, pin it for that run:
`GEMINI_MODEL=gemini-3.5-flash-lite GEMINI_FALLBACK_MODELS=[] make eval`.

## How it works

```mermaid
flowchart LR
    subgraph sources[Free data sources]
        NSE[NSE via nselib / jugaad-data]
        YF[Yahoo Finance]
        IIMA[IIMA factor library]
        RSS[News RSS]
    end
    subgraph data[Data layer]
        ING[Ingestion jobs<br/>cache, reconcile, adjust]
        PG[(PostgreSQL<br/>point-in-time data)]
    end
    subgraph agents[LangGraph agents]
        A[Module A<br/>Hypothesis Verifier]
        B[Module B<br/>Backtest Critic]
        C[Module C<br/>Stock Lens]
    end
    ENG[Statistical engine<br/>pure Python, no LLM imports]
    LLM[LLM provider<br/>Ollama / Groq / Gemini]
    SBX[Sandbox<br/>untrusted strategy code]
    API[FastAPI]
    UI[React frontend]

    NSE --> ING
    YF --> ING
    IIMA --> ING
    RSS --> ING
    ING --> PG
    PG --> A & B & C
    A & B & C --> ENG
    A & B & C -. spec and prose only .-> LLM
    B --> SBX
    A & B & C --> API --> UI
```

**Module A, step by step:** `formalize` (LLM: claim → spec) → `clarify` (pauses and asks you
if the claim is too vague) → `audit_spec` (deterministic: whitelisted signal, valid dates,
enough data, no survivorship-biased period; errors go back to the LLM up to three times) →
`run_tests` → `apply_verdict` (fixed rules + false-discovery correction) → `explain` (LLM) →
`grounding_check` (every number in the text must exist in the results, or the text is
regenerated and finally dropped) → `persist`.

**The engine** ([backend/engine/](backend/engine/)): a daily quantile-portfolio backtester
with a one-session execution lag built in and Indian transaction costs; Newey–West t-tests;
stationary block bootstrap; out-of-sample, regime and cost-stress checks; Benjamini–Hochberg
across every hypothesis ever tested; market-model event studies with Patell/BMP tests and
placebo dates; HAC factor regressions; Deflated Sharpe and PBO. A test fails the build if this
package ever imports an LLM library or any other layer of the application.

**A claim is "supported" only if all of these hold:** enough data; FDR-adjusted p < 0.05;
the full-sample effect has the claimed sign; the out-of-sample effect has the claimed sign; it
survives twice the transaction costs; and it holds in at least one market regime.

**The Backtest Critic** combines AST rules (where is the suspicious code?), canary tests run
in a sandbox (does the strategy's behaviour actually depend on the future?), and an LLM
reviewer whose findings stay "unverified" unless a rule or canary of the same type backs them.

Design decisions and their reasons are in [DECISIONS.md](DECISIONS.md); the full specification
is in [PROJECT_SPEC.md](PROJECT_SPEC.md).

## Run it

Requirements: Python 3.11+, [uv](https://docs.astral.sh/uv/), Node 20+, PostgreSQL 16+ (or
Docker), and optionally [Ollama](https://ollama.com).

### With Docker

```bash
cp .env.example .env
docker compose --profile llm up -d --build          # postgres, api, worker, frontend, ollama
docker compose exec ollama ollama pull qwen2.5:7b-instruct
docker compose run --rm api python -m backend.data_layer.ingest seed --years 10   # ~1 hour
```

Open http://localhost:3000. The API documentation is at http://localhost:8000/docs.

### Without Docker (Windows)

```powershell
copy .env.example .env
.\scripts\tasks.ps1 install      # Python and frontend dependencies
.\scripts\tasks.ps1 db           # private Postgres on port 5433 (uses an installed PostgreSQL)
.\scripts\tasks.ps1 migrate
.\scripts\tasks.ps1 seed         # 10 years of NIFTY 50 data, about an hour, resumable
.\scripts\tasks.ps1 api          # terminal 1
.\scripts\tasks.ps1 frontend     # terminal 2  ->  http://localhost:5173
```

On macOS/Linux the same targets exist in the `Makefile` (`make install`, `make seed`, …).

### Language model

- **Ollama (default):** install it, run `ollama pull qwen2.5:7b-instruct`, done.
- **Groq or Gemini free tier:** set `LLM_PROVIDER` and the key in `.env`. If the API fails or
  runs out of quota, H₀ falls back to Ollama. Gemini's free quota is per model and small (20
  requests a day for `gemini-3.5-flash` when this was written), so H₀ tries `GEMINI_MODEL`,
  then each of `GEMINI_FALLBACK_MODELS`, then Ollama. Answers are cached on disk, so repeating
  a run costs no quota.
- **No model at all:** the Verifier's "specify the test directly" form, the Stock Lens
  standard checks and the Backtest Critic's static rules and canaries all work; you get
  verdicts without prose.

### Useful commands

| Command | What it does |
|---|---|
| `make test` | fast tests (`make test-all` adds the multi-seed statistical tests) |
| `make lint` / `make typecheck` | ruff, mypy (strict) |
| `make eval` | reproduce every number in the Results section |
| `make daily` | incremental data update |
| `make worker` | daily ingestion after the NSE close, then the watchlist re-check |
| `uv run python scripts/demo_runs.py` | one run per module against a running stack |

## API

All endpoints except `/health` need the `X-API-Key` header (the frontend's proxy adds it).

| Endpoint | Purpose |
|---|---|
| `POST /hypotheses` | start a Verifier run (`claim`, optional `spec`) → `run_id` |
| `POST /hypotheses/{run_id}/clarify` | answer a clarification question |
| `GET /hypotheses/{id}` | spec, tests, verdict, explanation, chart data |
| `POST /strategies` · `GET /strategies/{id}` | Backtest Critic |
| `GET /stocks/search?q=` · `GET /stocks/{symbol}` · `POST /stocks/{symbol}/lens` | Stock Lens |
| `GET /runs/{run_id}/status` | live progress, node by node |
| `GET /history/ledger` · `GET /watchlist` | every hypothesis tested; re-checks of supported claims |
| `GET /health` · `GET /data/freshness` · `GET /meta` | status |

## Repository layout

```
backend/
  engine/        statistics only: backtest, tests, event study, factor models, overfitting, verdicts
  data_layer/    sources, corporate-action adjustment, point-in-time universe, ingestion
  critic/        AST rules, sandbox, canary tests, trust score
  agents/        LLM providers, schemas, grounding check, the three LangGraph graphs, prompts
  evals/         hypothesis benchmark, bug corpus, baselines, `run_all`
  api/           FastAPI app      db/  SQLAlchemy models and stores      worker.py  daily jobs
frontend/        React + Vite + TypeScript + Tailwind + Recharts + Monaco
data/reference/  hand-curated index changes, symbol aliases
data/benchmarks/ benchmark claims and the strategy bug corpus (generated, committed)
results/         evaluation output
tests/           unit, property, integration and API tests
```

## Limitations

- **Universe.** Only NIFTY 50 is ingested (68 stocks including former members), and
  point-in-time membership is known from 29 March 2019. Tests on the index cannot start
  earlier. Fifty stocks give limited statistical power for cross-sectional effects.
- **Data sources are unofficial.** `nselib` and `jugaad-data` scrape public NSE pages and can
  break without notice. Downloads are cached, checked for completeness and reconciled against
  Yahoo, but they are not exchange-certified data.
- **Corporate actions.** Splits, bonuses and dividends are adjusted; demergers are adjusted
  with an estimate; rights issues are logged but not adjusted (a few percent each).
- **Earnings data** comes from Yahoo and covers EPS surprises only. When Yahoo gives no time
  of day, the announcement is assumed to be after the close.
- **Long–short results are statistical spreads.** Holding a short overnight in India needs
  futures or securities lending; the cost model does not include that.
- **Multiple testing.** Benjamini–Hochberg is applied to the ledger as it stands, so an
  adjusted p-value can rise as more hypotheses are tested (the watchlist flags this). A
  sequential procedure such as online FDR would be the rigorous fix. Re-testing a supported
  claim on new data is treated as monitoring and is not corrected for repeated looks.
- **The sandbox is a tripwire, not a jail.** It blocks imports, network, processes and file
  writes and enforces time and memory limits, but it is not a hardened multi-tenant boundary.
  Run the stack in the provided containers, and do not expose it to untrusted users.
- **Small local models** sometimes mis-formalise a claim. The audit catches invalid specs but
  cannot catch a valid spec for the wrong claim, which is why the assumptions made are shown
  with every result.
- **Not built:** news embeddings, US stocks, NIFTY 100/200 universes, SSE streaming (the UI
  polls).

## License

MIT
