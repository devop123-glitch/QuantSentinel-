# Design decisions

One short entry per important decision: what was chosen and why. Each one is something you
should be able to defend in an interview. Grouped by area; numbers are stable references.

---

## Architecture and tooling

**D-001 — The engine boundary is enforced by a test.**
`backend/engine/` may import only itself, the standard library and numeric libraries: no LLM
library and no other `backend` layer. `tests/test_import_boundary.py` checks this statically
(AST, including relative and dynamic imports) and at runtime (`sys.modules` in a fresh
interpreter), and the checker has its own tests.
*Why:* "no LLM-produced number reaches the user" becomes a structural guarantee, and every
statistic is a pure function of its inputs: reproducible and testable on synthetic data.

**D-002 — uv with a committed lockfile.** `uv.lock` pins every transitive dependency; the
Dockerfile installs with `uv sync --frozen`.
*Why:* reproducibility has to cover the environment as well as the data.

**D-003 — psycopg 3 is the only Postgres driver.**
*Why:* LangGraph's Postgres checkpointer is built on it; one driver, one set of semantics.

**D-004 — Graphs depend on small protocols, not on infrastructure.** `MarketDataProvider`,
`StockContextProvider`, `ResearchStore`, `RunStore` and `LLMProvider` each have a Postgres/real
implementation and an in-memory/synthetic one.
*Why:* the same graph code runs in production, in unit tests (no database, no model) and in
the evaluation benchmark.

**D-005 — `/health` reports "degraded" instead of failing when Postgres is down.**
*Why:* liveness and readiness are different questions; a database blip should not make an
orchestrator restart a healthy process.

**D-006 — Runs execute in a thread pool inside the API process; scheduled work runs in a
separate worker.** Run state is checkpointed in Postgres after every node, so a run waiting
for clarification survives a restart (covered by an integration test).
*Why:* one job a day does not need a queue. Redis is kept only as an optional shared store
for the rate limiter.

**D-007 — Strict typing on our own code, `Any` at library boundaries.** mypy runs in strict
mode; pandas/scipy/statsmodels are treated as untyped.
*Why:* their stubs reject a lot of valid pandas code and caught no real bugs here.

**D-008 — Local development without Docker is a first-class path.** `scripts/dev_db.ps1`
runs a private Postgres cluster on port 5433; Docker Compose publishes on the same port.
*Why:* Docker Desktop did not start on the development machine, and the port avoids a clash
with an existing local Postgres on 5432.

**D-072 — Hosting: Render web services + Neon Postgres + a GitHub Actions daily job.**
`render.yaml` defines two free Docker web services: the API, which migrates and then serves,
and the nginx frontend, which still adds `X-API-Key` on the server side. The database is
Neon's free Postgres. The worker's daily cycle runs as a scheduled GitHub Actions workflow
(`backend.worker --once`). The initial 10-year seed is loaded from the development machine,
not from the cloud.
*Why:* the free-only rule. Render's free Postgres is deleted after 30 days, and its free plan
has no background workers or cron jobs. Free Render services cannot receive private-network
traffic, so the frontend proxies to the API's public HTTPS URL, with `Host` set to the
upstream. NSE endpoints often refuse requests from datacenter IPs, so the seed runs from a
home connection. In the daily job, yfinance, the last price source, is the fallback if the
NSE refuses.
*Limits:* free services sleep after about 15 idle minutes, so the first request is slow. An
instance has 512 MB of RAM, less than the sandbox's 1536 MB cap for strategy code, so a
heavy strategy can restart the API. Behind the proxy, the rate limiter sees one client
address, so all visitors share the limits.
*Neon closes idle connections when it scales to zero,* so both connection pools test a
connection before using it: SQLAlchemy with `pool_pre_ping`, and the LangGraph checkpointer's
psycopg pool with `check=ConnectionPool.check_connection`. Without that check, the first run
after an idle spell failed with `AdminShutdown`.

## Data layer

**D-010 — Sources are reconciled on returns, not price levels.** Yahoo's "Close" is already
split-adjusted (TCS shows 1792.90 on 25-May-2018; the stock traded near 3586), NSE's is raw.
*Why:* returns are invariant to a constant scale factor, so two correct sources agree except
on ex-dates, which are reported as "explained".

**D-011 — The trading calendar is derived from the dates NIFTY 50 actually printed.**
*Why:* hand-typed holiday lists go stale and miss special sessions; the exchange's own prints
do not.

**D-012 — Two silent traps in the unofficial NSE libraries are handled explicitly.**
jugaad-data returns session timestamps as UTC with the timezone dropped, so the 15-June
session appears as 14-June 18:30; and it requests every series, so block-deal rows come back
mixed in with EQ rows.
*Why:* the first stamps every bar a day early (a lookahead bug); the second duplicates dates.

**D-013 — Every download is checked for completeness before it is stored.** NSE's index
endpoint silently returns only the first ~70 rows of a longer request.
*Why:* an incomplete series looks exactly like valid data. Sources must raise, never return
partial or empty frames; ingestion falls back to the next source and logs the failure.

**D-014 — Point-in-time index membership is reconstructed backwards from today's official
list plus a curated change log**, and the reconstruction rejects an inconsistent log. Tests on
an index universe must start on or after `coverage_start` (2019-03-29).
*Why:* today's list contains only survivors. Refusing earlier dates is better than quietly
testing on a biased universe.

**D-015 — Earnings become "known" on the first session whose close can reflect them.**
Announced at or after 15:30 IST, on a holiday, or at an unknown time → next session.
Announcements from before the price history begins are dropped.
*Why:* being a day late weakens a real effect slightly; being a day early is lookahead.

**D-016 — Prices are adjusted backwards for splits, bonuses and dividends; demergers are
adjusted with the ex-date open ÷ previous close.** Rights issues are logged but not adjusted.
*Why:* NSE runs a price-discovery session on a demerger ex-date, so the open is the market's
own estimate of the value that stayed. Without it Tata Motors' demerger looks like a −40% day.
A detector flags any remaining one-day move above 35% for review.

**D-017 — Ingestion is incremental and resumable**, and never runs inside a request handler.
*Why:* the full seed takes about an hour of polite requests; the daily job should take seconds.

**D-018 — Outbound HTTPS trusts the operating-system certificate store.**
*Why:* TLS-inspecting proxies and antivirus re-sign traffic with a root that only the OS knows.

**D-019 — Earnings surprises come from Yahoo; news embeddings are not computed.**
*Why:* NSE's results feed requires fetching one XBRL file per filing. The `embedding` column
exists (as JSON, since the stock Postgres image has no pgvector) but nothing needs it yet, and
`sentence-transformers` would add about 2 GB of dependencies for no current feature.

## Statistical engine

**D-020 — Signals are lagged one session by construction.** A signal dated t trades at the
close of t+1 and first earns the return of t+2.
*Why:* trading at the same close the signal was computed from is not executable. A test shows
that even a signal equal to tomorrow's return earns nothing under this lag.

**D-021 — Weights are held constant between rebalances.**
*Why:* simpler and vectorised; with monthly rebalancing the ignored drift turnover is small.
It slightly understates costs, which the 2× cost rule more than covers.

**D-022 — Long-only portfolios are tested against the equal-weight universe.**
*Why:* any long-only stock portfolio has a positive mean in a rising market. Testing the raw
mean would "support" every long-only claim.

**D-023 — Newey–West t-test as the primary test; two-sided p-value plus a sign rule.**
*Why:* returns of a portfolio held for a month are autocorrelated, so the plain t-test rejects
too often (shown in a simulation test). Two-sided p with a required sign is a one-sided test
at α/2: deliberately conservative.

**D-024 — Regime labels use only past data** (expanding VIX median, 200-day average, both
lagged a day). *Why:* a full-sample median would leak the future into the split.

**D-025 — Benjamini–Hochberg over a ledger with one entry per distinct hypothesis, written
the moment a test produces its p-value.** The key is what was tested (universe, signal,
parameters, direction, start), not the wording.
*Why:* FDR control suits a tool that tests hundreds of claims better than Bonferroni. Asking
the same question twice must not make every later claim harder to support, and concurrent runs
must correct for each other even while an explanation is still being written. Adjusted
p-values can rise as the ledger grows; the stored one is the value at test time and the
watchlist flags claims that would no longer pass. Online FDR (e.g. LORD) is future work.

**D-026 — Event studies use the BMP test as primary, Patell alongside, plus a placebo test
on random dates.** *Why:* BMP is robust to the variance increase that events cause; the
placebo asks "is this unusual for this stock?" with no distributional assumption.

**D-027 — Verdict rules are deterministic, versioned and stored with every verdict.**
"Rejected" means "not supported by this test on this data", never "proven false".

**D-028 — Transaction costs model Indian delivery trades** (STT, exchange and SEBI fees, GST,
stamp duty, 5 bp slippage: about 0.32% per round trip). The short leg is charged the same
rates. *Why honest caveat:* overnight shorts in India need futures or SLB, so a long–short
result is a statistical spread, not a directly tradable return.

**D-029 — `size_proxy` uses traded value, not market capitalisation.**
*Why:* point-in-time share counts are not available for free; the name says it is a proxy.

## LLM layer and agents

**D-030 — Providers are called over REST with httpx; no SDK or LangChain wrappers.**
LangGraph is used for what it is good at: stateful graphs, interrupts and checkpoints.
*Why:* three small adapters are easier to test and reason about than three SDK dependency
trees, and give exact control over JSON mode, caching, retries and audit logging.

**D-031 — Two deterministic gates surround every LLM call.** Specs must pass the audit
(whitelist, parameter bounds, data availability, no future or biased dates); prose must pass
the grounding check (every number and date must exist in the engine's results, with rounding;
integers must match exactly) and contain no advice. Failed prose is regenerated up to twice,
then dropped: the verdict is shown without it.

**D-032 — The explanation model sees a compact "facts" document, not the full results.**
*Why:* small local models copy numbers more reliably from a short flat document. Grounding is
still checked against the full results.

**D-033 — A caller can supply the spec directly and skip the LLM.** It passes the same audit;
an invalid one fails instead of being "repaired".
*Why:* the product stays usable when no model is available, and experts can state exactly
what they want tested.

**D-034 — A model that is not running fails fast; rate limits and timeouts are retried with
jittered backoff; cloud providers fall back to Ollama.**
*Why:* a refused connection will not succeed a second later, and retrying made every run slow.

**D-035 — News headlines only suggest claims.** They are passed to the model as untrusted
text; each proposed claim goes through the same formalise → audit → test pipeline. The six
standard checks per stock are fixed templates with no LLM involved.

**D-036 — A used-up quota is a different error from a rate limit.** A 429 whose wait time is
over 90 seconds (Gemini's free tier: 20 requests per day per model, "retry in 12 hours")
raises `LLMQuotaError`. It is not retried, it opens a circuit breaker on that provider until
the stated time (cached answers are still served), and the quota's name and limit are kept in
the error shown to the user. A short 429 is retried after the wait the server asks for.
*Why:* found in the first live run. Backoff against a daily quota only makes every run slow,
and the 200-character error we used to keep hid the reason, so the UI said "cannot connect to
Ollama" when the real cause was the Gemini quota. A failing fallback now reports both errors.

**D-037 — Gemini is a chain of models, then Ollama.** `GEMINI_MODEL`, then each of
`GEMINI_FALLBACK_MODELS`, then the local model. The model that actually answered is stored
with each call in `llm_calls`.
*Why:* free-tier quotas are per model, so the lighter model still answers when the main one is
used up. The model names are config, not code: Google retires them often (the 2.0 and 2.5
names we first used no longer exist for new keys).

## Backtest Critic

**D-040 — Untrusted code runs behind five layers:** a static pre-check (import whitelist, no
`eval`/`open`/`getattr`, no dunder access), a separate process with a stripped environment,
restricted builtins and a guarded import, an audit hook denying network, process and
file-write events, and time and memory limits applied to the whole process tree. Results come
back as Parquet/JSON, never pickle.
*Why honest caveat:* audit hooks are a tripwire, not a jail; the container is the real
boundary. (The process-tree detail matters on Windows, where a virtual-env `python.exe` is a
launcher for the real interpreter.)

**D-041 — Static rules say where; canaries say whether.** The future-scramble canary shuffles
all data after a decision date and requires identical weights on that date.
*Why:* it catches lookahead that no pattern matches (a whole-history z-score), which the
benchmark confirms: static rules alone miss that bug class entirely.

**D-042 — "Corrected Sharpe" has a fixed definition:** point-in-time universe, one extra
session of delay, Indian costs, and — if lookahead was found — weights rebuilt by re-running
the strategy every five sessions on data truncated at that date.

**D-043 — An LLM finding is "confirmed" only if a static rule or failed canary of the same
type supports it.** Unverified findings cost at most 6 trust points in total.
*Why:* the LLM can point; it cannot convict.

**D-044 — The trust score is an itemised sum of documented deductions** (see
`backend/critic/scoring.py`), not a model output. PBO is not computed when the strategy has
lookahead: ranking variants that all read the future is meaningless.

## Evaluation

**D-050 — Ground truth is claimed only where it exists by construction.** Planted effects
(true) and placebo/noise/wrong-direction/single-year claims (false) give acceptance rates.
Literature anomalies on NIFTY 50 are reported separately as a replication rate.
*Why:* nobody knows whether momentum "really" exists among 50 large caps since 2019.

**D-051 — Calibration is measured only on claims where the null is exactly true.**
*Why:* a wrong-direction claim has a real effect and a tiny p-value; counting it as a false
alarm of the test would be wrong.

**D-052 — The bug corpus injects exactly one bug per file by a single small text edit**, and
one bug type has no static rule on purpose. Building it exposed two real gaps in the rules
(`shift(-n)` with a variable; a docstring silencing the unadjusted-price rule), now fixed.

**D-053 — LLM baselines run only when a model answers;** otherwise the report says "not run".

**D-054 — An item the model did not answer is "unanswered", never "wrong".** A claim or file
with no answer (quota, outage) is left out of every baseline rate, and the report shows how
many were answered. Answers are cached, so a run stopped by a daily quota continues the next
day.
*Why:* scoring a missing answer as a miss would make the LLM baseline look worse than it is
and our system better, which is the dishonest direction for the error to go.

**D-055 — A baseline is run on one named model, and the report counts who answered.** For the
evaluation the provider chain is pinned to a single model (`GEMINI_MODEL=…` and
`GEMINI_FALLBACK_MODELS=[]` in the environment of that run), and `SUMMARY.md` lists the
answered calls per model, counted from the call log.
*Why:* the chain of D-037 is right for the product (some answer beats none) and wrong for a
measurement: when the main model's daily quota resets half-way, the first twenty claims would
be judged by one model and the rest by another, and the single model name printed from the
first probe would be false. Counting from the log makes a mixed run visible instead of silent.

## Frontend

**D-060 — The browser never sees the API key.** The dev server and nginx proxy `/api` and add
the header server-side.

**D-061 — Run ids live in the URL** (`?run=…`), so any result can be reloaded or shared.

**D-062 — Charts follow one system:** two series colours in a fixed order (indigo, then
teal; now cyan, then violet: see D-067), one axis, an ARIA label and a table view under every chart. The pair was checked with a
colour-vision validator for both themes (light: deutan ΔE 22, tritan 12; dark: 22 and 12), and
the dark pair is chosen for the dark surface rather than flipped. Monaco is bundled (works
offline) and loaded only on the page that needs it.

**D-063 — One design system, defined as tokens in `frontend/src/tokens.css`.** Colours, fonts,
radii and shadows are CSS variables read by Tailwind; shared pieces (cards, tables, inputs,
badges, the decision banner, the stepper) live in `components/ui.tsx`, so no page contains a
hex value or styles these by hand. Two bundled fonts: Inter for the interface and JetBrains
Mono, with fixed-width digits, for every statistic, so columns of numbers line up. Icons are
Lucide only. Dark mode is one block of overrides switched by `data-theme` (a toggle in the top
bar; the operating system's setting is the default). *Palette and default theme superseded by
D-067; the token mechanism stands.*
*Why:* a result page is mostly numbers, and numbers set in the interface font do not align;
and bundling the fonts keeps the rule that the app fetches nothing from a third party.

**D-065 — Decision colours describe the claim, not the null hypothesis.** Emerald means the
claim is supported, rose means it is rejected, amber means inconclusive or borderline, always
with an icon and the word. The decision on H₀ is stated in words under the verdict, read from
the engine's own significance rule.
*Why:* textbook convention colours "reject H₀" red, but here rejecting H₀ is what makes a
claim *supported*; a red "Supported" banner would read as an error. For the same reason no
chart uses a decision colour: the significant region is a tint of the brand colour.

**D-066 — The significance chart plots p against α, not a t-distribution with critical
values.** It places the engine's raw p, FDR-adjusted p and α on a logarithmic p-value axis.
*Why:* the verdict is decided by the *adjusted* p-value. A bell curve with ±1.96 and the
observed t would show the raw test, and could show "inside the rejection region" for a claim
the false-discovery correction then rejects. The interface also never computes a critical
value itself: every number on the chart is one the engine produced.

**D-064 — Timestamps are shown in the viewer's local time; dates are shown as dates.** The
API sends timestamps with an offset. The UI used to cut the string and label it "UTC", which
was wrong by 5½ hours on a machine in India. A calendar date ("prices through") has no time
zone and is formatted without one.

**D-067 — "Midnight Terminal": a dark-first palette, adjusted for contrast.** Near-black
surfaces (#070B14 / #0D1321 / #131B2E), slate text, cyan (#22D3EE) for actions and the first
chart series, violet second. Dark is the default whatever the OS says; light mode and a
colour-blind mode (decision colours emerald/rose → blue/orange) are attribute overrides in
`tokens.css`, set from the top bar or the command palette. Where the brief's colours fail WCAG
AA they were changed, not used: secondary text is #94A3B8 (the brief's #64748B is 3.9:1 on the
surface, so it is kept as `faint` for hairlines only); text on cyan is near-black (white is
1.8:1); violet text is #A78BFA; light-mode cyan text is #0E7490. Every pair was checked with a
script. D-065 still holds: decision colours never colour a chart series.
*Why:* a result page is read for minutes at a time, and a dark, low-glare surface with one
accent keeps attention on the numbers. Contrast is not negotiable for a tool whose output is text.

**D-068 — Numbers are never animated, and the UI computes no new statistic.** KPI tiles show
the engine's value as it is, with no count-up. A delta chip states a direction and quotes both
engine values ("below the 3.16 reported"); it never shows a difference the engine did not
compute. Sparklines draw engine series that are also charted, with a table, on the same page.
The brief's drawdown ("underwater") chart was not added: drawdown would be a statistic computed
in the browser, so it belongs in the engine (with an ENGINE_VERSION bump) first.
*Why:* a count-up shows numbers that were never produced (a p-value sweeping past 0.05 on its
way to 0.3), and "every number comes from the engine" has to include the interface.

**D-069 — 3D only where it explains something, drawn without a 3D library.** The landing page
shows the null hypothesis as a surface: Student's t densities from ν = 2 to the normal, with
the 5% rejection tails shaded, so the viewer sees why less data needs a bigger statistic. It is
drawn from formulas and textbook critical values, labelled as an illustration, and shows no
engine result. The brief's other scenes (volatility surface, efficient frontier, correlation
terrain, Monte Carlo fans, globe) were not built: the engine produces none of that data, and a
scene of invented numbers would break the rule above. The renderer is a ~200-line Canvas 2D
perspective projector (`components/three/`) instead of three.js / React Three Fiber, which
would add ~150 KB gzipped to draw 14 curves. It is lazy-loaded (2.4 KB gzipped), caps the
pixel ratio at 2, pauses off-screen and in hidden tabs, draws a still frame with
prefers-reduced-motion, and falls back to the 2D curve on narrow or low-power devices. A text
summary carries the same content.

**D-070 — Shell: icon sidebar, command palette, code-split pages.** A collapsible icon
sidebar (a bottom tab bar on phones) replaces the top navigation, and a command palette
(Ctrl/⌘ K or "/") jumps to pages, changes display settings, and searches stocks through the
existing `/stocks/search`. The top bar shows the NSE session by the clock, labelled "trading
hours" because exchange holidays are not known, and the latest price date from
`/data/freshness`. Module pages are lazy routes, so the landing page ships without Recharts
(main chunk 233 → 99 KB gzipped). No new runtime dependency was added: motion is CSS, not
Framer Motion; charts stay on Recharts, restyled, not TradingView Lightweight Charts.
*Why:* each library the brief named duplicates something the app already does; fewer
dependencies keeps the bundle small and every API in use verifiable.

**D-071 — Data cards do not move under the pointer.** Cards get a 1px inner glow on hover; only
cards that are links lift. Tables sort on the client (reordering only, missing values last)
and have a compact-density setting.
*Why:* a card full of numbers that shifts while being read is harder to read.
