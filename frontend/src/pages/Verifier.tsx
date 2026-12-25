import { BadgeCheck, FlaskConical, Play } from "lucide-react";
import { useEffect, useState } from "react";
import { useSearchParams } from "react-router-dom";

import { api, ApiError, fmtNum, fmtP, fmtPct, type Hypothesis } from "../api";
import { CumulativeChart, SignificanceScale } from "../components/charts";
import { RunProgress, runFraction, useRun, WorkflowPreview } from "../components/RunProgress";
import {
  Button, Card, Chips, DecisionBanner, EmptyState, ErrorBox, Field, Hypotheses, PageHeader, Prose,
  ResultSkeleton, RuleList, SectionTitle, Segmented, Stat, StatusPill, Tag, TwoColumn,
} from "../components/ui";

const EXAMPLES = [
  "High-momentum NIFTY 50 stocks outperform over the next month",
  "Low-volatility NIFTY 50 stocks beat high-volatility ones",
  "In the simulated momentum market, past winners keep winning",
  "In the simulated noise market, last month's losers bounce back",
];

const TEST_LABELS: Record<string, string> = {
  newey_west_mean_return: "Mean daily return (Newey–West t-test)",
  bootstrap_sharpe: "Sharpe ratio (block-bootstrap 95% CI)",
  out_of_sample_mean_return: "Out-of-sample mean return",
  "cost_stress_1x": "Net of costs (1×)",
  "cost_stress_2x": "Net of costs (2×)",
  "cost_stress_3x": "Net of costs (3×)",
  regime_vix_high_vix: "High India VIX days",
  regime_vix_low_vix: "Low India VIX days",
  regime_trend_bull: "Bull market (NIFTY above 200-day average)",
  regime_trend_bear: "Bear market (NIFTY below 200-day average)",
};

export default function Verifier() {
  const [claim, setClaim] = useState("");
  // The run id lives in the URL (?run=...), so a result can be reloaded or shared as a link.
  const [params, setParams] = useSearchParams();
  const runId = params.get("run");
  const setRunId = (id: string) => setParams({ run: id });
  const [answer, setAnswer] = useState("");
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [hyp, setHyp] = useState<Hypothesis | null>(null);
  const { run, error: runError, refresh } = useRun(runId);

  useEffect(() => {
    setHyp(null);
    if (run && run.status !== "running" && run.result_id) {
      api.hypothesis(run.result_id).then(setHyp).catch(() => undefined);
    }
  }, [run?.status, run?.result_id]); // eslint-disable-line react-hooks/exhaustive-deps

  const submit = async (text: string, spec?: Record<string, unknown>) => {
    setSubmitError(null);
    setBusy(true);
    try {
      const { run_id } = await api.startHypothesis(text, spec);
      setRunId(run_id);
    } catch (e) {
      setSubmitError(e instanceof ApiError ? e.message : "Could not start the run.");
    } finally {
      setBusy(false);
    }
  };

  const sendAnswer = async () => {
    if (!runId || !answer.trim()) return;
    try {
      await api.clarify(runId, answer.trim());
      setAnswer("");
      refresh();
    } catch (e) {
      setSubmitError(e instanceof ApiError ? e.message : "Could not send the answer.");
    }
  };

  const res = hyp?.results;
  const verdict = hyp?.verdict;
  const running = run?.status === "running";
  const tooShort = claim.trim().length > 0 && claim.trim().length < 8;
  const alpha: unknown = res?.thresholds?.alpha;
  const loadingResult = running || (run?.status === "completed" && run.result_id !== null && !hyp);

  const inputs = (
    <>
      <Card title="Claim" subtitle="Say it in your own words. A language model turns it into a test specification.">
        <form
          onSubmit={(e) => {
            e.preventDefault();
            if (claim.trim().length >= 8) submit(claim.trim());
          }}
        >
          <label htmlFor="claim" className="sr-only">Your claim</label>
          <textarea id="claim" value={claim} onChange={(e) => setClaim(e.target.value)} rows={3} maxLength={600}
            aria-describedby={tooShort ? "claim-help" : undefined} aria-invalid={tooShort}
            placeholder="e.g. NIFTY 50 stocks near their 52-week high outperform over the next quarter"
            className="input w-full resize-y text-base leading-relaxed" />
          {tooShort && (
            <p id="claim-help" className="m-0 mt-1.5 text-xs text-warn-ink">A claim needs at least 8 characters.</p>
          )}
          <div className="mt-4">
            <Button type="submit" icon={<Play size={15} aria-hidden="true" />}
              progress={running ? runFraction(run) : undefined}
              disabled={busy || claim.trim().length < 8 || running}>
              {running ? "Testing…" : "Test this claim"}
            </Button>
          </div>
          <p className="eyebrow m-0 mt-6 mb-2">Examples</p>
          <ul className="m-0 list-none space-y-1.5 p-0">
            {EXAMPLES.map((ex) => (
              <li key={ex}>
                <button type="button" onClick={() => setClaim(ex)}
                  className="w-full cursor-pointer rounded-lg border border-transparent px-3 py-2 text-left text-13 leading-snug text-muted transition-colors duration-150 hover:border-line hover:bg-elevated hover:text-ink">
                  {ex}
                </button>
              </li>
            ))}
          </ul>
        </form>
        {submitError && <div className="mt-4"><ErrorBox message={submitError} /></div>}
        <DirectSpecForm disabled={busy || running} onSubmit={submit} />
      </Card>

      <Card title="Workflow" aside={run ? <StatusPill status={run.status} /> : undefined}>
        {run ? <RunProgress run={run} /> : <WorkflowPreview module="A" />}
      </Card>
    </>
  );

  const results = (
    <>
      {runError && <ErrorBox message={runError} />}

      {!run && !runError && (
        <EmptyState icon={FlaskConical} title="No test has run yet">
          State a claim on the left and run it. The verdict, the statistics behind it, a significance scale and
          a plain-language explanation will appear here.
        </EmptyState>
      )}

      {run?.status === "awaiting_clarification" && (
        <section className="animate-rise rounded-xl border border-warn-line bg-warn-bg p-6">
          <h2 className="m-0 text-base font-semibold text-ink">The claim needs clarifying before it can be tested</h2>
          <p className="m-0 mt-2 text-sm leading-relaxed text-ink-2">{run.question}</p>
          <div className="mt-4 flex flex-col gap-2 sm:flex-row">
            <input value={answer} onChange={(e) => setAnswer(e.target.value)} aria-label="Your answer"
              onKeyDown={(e) => e.key === "Enter" && sendAnswer()} className="input min-w-0 flex-1" />
            <Button onClick={sendAnswer} disabled={!answer.trim()}>Send answer</Button>
          </div>
        </section>
      )}

      {run?.status === "failed" && <ErrorBox message={run.error ?? "The run failed."} />}

      {loadingResult && <ResultSkeleton label="Running the tests" />}

      {hyp && verdict && res && (
        <>
          <DecisionBanner verdict={verdict.verdict} claim={hyp.raw_claim} reasons={verdict.reasons} />

          <Card title="Key statistics">
            <div className="stagger grid gap-4 sm:grid-cols-2 xl:grid-cols-3">
              <Stat label="p-value, FDR-adjusted" value={fmtP(verdict.adjusted_p)} size="lg"
                hint={`corrected for ${res.multiple_testing?.hypotheses_in_ledger_including_this} hypothesis test(s) on record`} />
              <Stat label="p-value, raw" value={fmtP(verdict.raw_p)} hint="two-sided, before correction" />
              <Stat label="t-statistic" value={fmtNum(res.primary_test?.t_stat)} hint="Newey–West" />
              <Stat label="Annualised return" value={fmtPct(res.primary_test?.ann_mean_return)}
                spark={res.chart?.cumulative_tested}
                hint="of the tested portfolio, after costs" />
              <Stat label="Sharpe ratio" value={fmtNum(res.sharpe_ratio)}
                hint={<>95% CI <span className="num">{fmtNum(res.bootstrap_sharpe_ratio?.ci_low)}</span> to <span className="num">{fmtNum(res.bootstrap_sharpe_ratio?.ci_high)}</span></>} />
              <Stat label="Daily returns" value={res.primary_test?.n ?? "–"} hint="observations in the test" />
            </div>
            {typeof alpha === "number" && verdict.adjusted_p !== null && (
              <>
                <SectionTitle>Significance</SectionTitle>
                <SignificanceScale rawP={verdict.raw_p} adjustedP={verdict.adjusted_p} alpha={alpha} />
              </>
            )}
          </Card>

          <Card title="Verdict rules" subtitle="A claim is supported only if every rule passes.">
            <RuleList reasons={verdict.reasons} />
          </Card>

          <Card title="What was tested">
            <Hypotheses h0="μ = 0" h1="μ ≠ 0"
              note="μ is the mean daily return of the tested portfolio after costs. The test is two-sided; a supported verdict also requires the sign the claim predicts." />
            <dl className="m-0 mt-5 grid gap-x-8 gap-y-4 text-sm sm:grid-cols-2">
              <Row k="Universe" v={`${res.universe?.name} (${res.universe?.n_symbols} stocks ever in it)`} />
              <Row k="Signal" v={`${res.signal?.name} ${JSON.stringify(res.signal?.params ?? {})}`} mono />
              <Row k="Portfolio" v={`${res.portfolio?.type?.replaceAll("_", " ")}, ${res.portfolio?.n_quantiles} groups`} />
              <Row k="Rebalanced every" v={`${res.portfolio?.rebalance_every_sessions} sessions, traded one session after the signal`} />
              <Row k="Period" v={`${res.sample?.start} to ${res.sample?.end}`} mono />
              <Row k="Round-trip cost assumed" v={fmtPct(res.costs?.round_trip_rate, 2)} mono />
            </dl>
            {res.assumptions?.length > 0 && (
              <>
                <SectionTitle>Assumptions made when formalising the claim</SectionTitle>
                <ul className="m-0 list-disc space-y-1.5 pl-5 text-sm leading-relaxed text-ink-2">
                  {res.assumptions.map((a: string) => <li key={a}>{a}</li>)}
                </ul>
              </>
            )}
          </Card>

          <Card title="Growth of 1 invested in the tested portfolio"
            subtitle="The shaded period is the out-of-sample part of the history.">
            <CumulativeChart dates={res.chart.dates} oosStart={res.chart.oos_start}
              caption="Cumulative growth of the tested portfolio"
              series={[
                { name: "After costs", values: res.chart.cumulative_tested },
                { name: "Before costs", values: res.chart.cumulative_gross },
              ]} />
          </Card>

          <Card title="Tests">
            <div className="tbl-wrap">
              <table className="tbl">
                <thead>
                  <tr>
                    <th>Test</th>
                    <th className="num">Statistic</th>
                    <th className="num">p-value</th>
                    <th className="num">95% interval</th>
                  </tr>
                </thead>
                <tbody>
                  {(hyp.tests ?? []).map((t) => (
                    <tr key={t.test_name}>
                      <td className="text-ink">
                        {TEST_LABELS[t.test_name] ?? t.test_name}
                        <span className="num block text-2xs text-muted">{t.test_name}</span>
                      </td>
                      <td className="num text-ink">{fmtNum(t.statistic)}</td>
                      <td className="num text-ink">{fmtP(t.p_value)}</td>
                      <td className="num text-muted">
                        {t.ci_low === null ? "–" : `${fmtNum(t.ci_low, 5)} to ${fmtNum(t.ci_high, 5)}`}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>

          <Card title="In plain language"
            aside={hyp.explanation
              ? <Tag tone="good" icon={BadgeCheck}>every number checked against the results</Tag>
              : <Tag tone="warn">no prose shown</Tag>}>
            {hyp.explanation ? (
              <Prose text={hyp.explanation} />
            ) : (
              <p className="m-0 max-w-prose text-sm leading-relaxed text-ink-2">
                The language model's explanation was not shown: either no model was available, or its text
                quoted a number that is not in the results. The verdict and tests above are unaffected.
              </p>
            )}
            <p className="m-0 mt-4 text-xs leading-relaxed text-muted">
              {hyp.explanation ? `Written by ${hyp.llm_model}. ` : ""}Data: {res.data_snapshot}. Engine {res.engine_version}, seed {res.seed}.
            </p>
          </Card>
        </>
      )}
    </>
  );

  return (
    <div className="space-y-8">
      <PageHeader eyebrow="Module A" title="Hypothesis Verifier">
        State a claim about which stocks out- or under-perform. Only whitelisted signals can be tested;
        anything else is sent back with a question rather than guessed.
      </PageHeader>
      <TwoColumn left={inputs} right={results} />
    </div>
  );
}

const SIGNAL_TEXT: Record<string, string> = {
  momentum: "past 12-month return (skipping the last month)",
  short_term_reversal: "return over the last month",
  volatility: "volatility",
  size_proxy: "traded value (a size proxy)",
  earnings_surprise: "latest earnings surprise",
  distance_from_52w_high: "closeness to the 52-week high",
  beta: "market beta",
};

/** Expert path: write the test specification yourself. No language model is involved in
 *  deciding what is tested; the same deterministic audit still applies. */
function DirectSpecForm({
  onSubmit, disabled,
}: {
  onSubmit: (claim: string, spec: Record<string, unknown>) => void;
  disabled?: boolean;
}) {
  const [universes, setUniverses] = useState<string[]>(["NIFTY 50"]);
  const [universe, setUniverse] = useState("NIFTY 50");
  const [signal, setSignal] = useState("momentum");
  const [direction, setDirection] = useState("positive");
  const [holding, setHolding] = useState(21);
  const [portfolio, setPortfolio] = useState("long_short");

  useEffect(() => {
    api.meta().then((m) => setUniverses(m.universes ?? ["NIFTY 50"])).catch(() => undefined);
  }, []);

  const go = () => {
    const verb = direction === "positive" ? "outperform" : "underperform";
    const claim = `In ${universe}, stocks ranked high on ${SIGNAL_TEXT[signal]} ${verb} over the next ${holding} sessions.`;
    onSubmit(claim, {
      universe, signal: { name: signal, params: {} }, expected_direction: direction,
      holding_period_days: holding, portfolio, n_quantiles: 5,
    });
  };
  return (
    <details className="disclosure mt-6 border-t border-line pt-4">
      <summary className="text-sm font-semibold text-ink-2 hover:text-ink">
        Or specify the test directly (no language model)
      </summary>
      <div className="mt-4 space-y-4">
        <Field label="Universe">
          <select className="input w-full" value={universe} onChange={(e) => setUniverse(e.target.value)}>
            {universes.map((u) => <option key={u}>{u}</option>)}
          </select>
        </Field>
        <Field label="Stocks ranked high on">
          <select className="input w-full" value={signal} onChange={(e) => setSignal(e.target.value)}>
            {Object.entries(SIGNAL_TEXT).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
          </select>
        </Field>
        <Segmented label="are claimed to" name="direction" value={direction} onChange={setDirection}
          options={[{ value: "positive", label: "Outperform" }, { value: "negative", label: "Underperform" }]} />
        <Chips label="over the next" name="holding" value={holding} onChange={setHolding}
          options={[
            { value: 5, label: "Week (5 sessions)" },
            { value: 21, label: "Month (21)" },
            { value: 63, label: "Quarter (63)" },
          ]} />
        <Segmented label="Compared as" name="portfolio" value={portfolio} onChange={setPortfolio}
          options={[
            { value: "long_short", label: "Top vs bottom fifth" },
            { value: "long_only", label: "Top fifth vs average" },
          ]} />
        <Button kind="secondary" onClick={go} disabled={disabled}>Run this test</Button>
      </div>
    </details>
  );
}

function Row({ k, v, mono }: { k: string; v: string; mono?: boolean }) {
  return (
    <div>
      <dt className="text-xs font-medium text-muted">{k}</dt>
      <dd className={`m-0 mt-1 leading-snug text-ink ${mono ? "num text-sm" : ""}`}>{v}</dd>
    </div>
  );
}
