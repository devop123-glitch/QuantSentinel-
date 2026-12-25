import { Check, CircleCheck, CircleHelp, Info, Minus, Play, ShieldCheck, TriangleAlert, Upload, X } from "lucide-react";
import { type LucideIcon } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { useSearchParams } from "react-router-dom";

import { api, ApiError, fmtNum, fmtPct, type Canary, type Finding, type Strategy } from "../api";
import { CumulativeChart, PairBars, TrustGauge } from "../components/charts";
import { CodeEditor } from "../components/CodeEditor";
import { RunProgress, runFraction, useRun } from "../components/RunProgress";
import {
  Button, Card, type DeltaInfo, EmptyState, ErrorBox, Field, PageHeader, ResultSkeleton, SectionTitle, SeverityTag,
  severityBar, Stat, StatusPill, Tag, TwoColumn,
} from "../components/ui";

const SAMPLE = `import pandas as pd

# Variants that were tried while developing the strategy.
PARAM_GRID = {"lookback": [21, 42, 63, 126, 189, 252], "top": [0.7, 0.8, 0.9]}


def generate_signals(prices: pd.DataFrame, lookback: int = 126, top: float = 0.8) -> pd.DataFrame:
    """Return target weights per date. Row t may only use data up to the close of t."""
    momentum = prices / prices.shift(lookback) - 1
    # BUG (for demonstration): this adds next week's return to the signal.
    momentum = momentum + prices.shift(-5) / prices - 1
    ranks = momentum.rank(axis=1, pct=True)
    return (ranks >= top).astype(float)
`;

const CANARY_TITLES: Record<string, string> = {
  future_scramble: "Future-scramble test",
  lag: "One-day lag test",
  noise: "Random-walk (noise) test",
  survivorship: "Survivorship test",
};

const STATUS_STYLE: Record<string, { Icon: LucideIcon; label: string; cls: string }> = {
  pass: { Icon: Check, label: "Passed", cls: "border-good-line bg-good-bg text-good-ink" },
  fail: { Icon: X, label: "Failed", cls: "border-critical-line bg-critical-bg text-critical-ink" },
  skipped: { Icon: Minus, label: "Skipped", cls: "border-line bg-inset text-muted" },
  error: { Icon: TriangleAlert, label: "Could not run", cls: "border-warn-line bg-warn-bg text-warn-ink" },
};

function canaryBars(
  c: Canary,
): { items: { label: string; value: number }[]; unit: string; digits?: number } | null {
  const m = c.metrics as Record<string, number | null>;
  const num = (k: string) => (typeof m[k] === "number" ? (m[k] as number) : null);
  if (c.name === "lag" && num("sharpe_no_lag") !== null && num("sharpe_one_day_lag") !== null)
    return { unit: "Sharpe", items: [
      { label: "No extra delay", value: num("sharpe_no_lag")! },
      { label: "One session later", value: num("sharpe_one_day_lag")! }] };
  if (c.name === "survivorship" && num("sharpe_current_members") !== null && num("sharpe_point_in_time") !== null)
    return { unit: "Sharpe", items: [
      { label: "Today's index members", value: num("sharpe_current_members")! },
      { label: "Members at each date", value: num("sharpe_point_in_time")! }] };
  if (c.name === "future_scramble" && num("n_dates") !== null)
    return { unit: "dates", digits: 0, items: [
      { label: "Decision dates checked", value: num("n_dates")! },
      { label: "Changed by the future", value: num("n_changed") ?? 0 }] };
  return null;
}

/** Direction of the corrected Sharpe against the reported one. Only the two engine values are
 *  shown; their difference is not computed here (a number the engine did not produce). */
function sharpeDelta(reported: number | null, corrected: number | null): DeltaInfo | undefined {
  if (reported === null || corrected === null) return undefined;
  const a = fmtNum(reported);
  const b = fmtNum(corrected);
  if (a === b) return { dir: "flat", text: "same as reported" };
  return corrected < reported
    ? { dir: "down", tone: "critical", text: `below the ${a} reported` }
    : { dir: "up", tone: "good", text: `above the ${a} reported` };
}

export default function Critic() {
  const [code, setCode] = useState(SAMPLE);
  const [name, setName] = useState("my strategy");
  const [universe, setUniverse] = useState("NIFTY 50");
  const [universes, setUniverses] = useState<string[]>(["NIFTY 50"]);
  const [useLlm, setUseLlm] = useState(true);
  const [params, setParams] = useSearchParams();
  const runId = params.get("run");
  const setRunId = (id: string) => setParams({ run: id });
  const [error, setError] = useState<string | null>(null);
  const [strategy, setStrategy] = useState<Strategy | null>(null);
  const [focusLine, setFocusLine] = useState<number | null>(null);
  const fileInput = useRef<HTMLInputElement>(null);
  const { run, error: runError } = useRun(runId);

  useEffect(() => {
    api.meta().then((m) => setUniverses(m.universes ?? ["NIFTY 50"])).catch(() => undefined);
  }, []);

  useEffect(() => {
    setStrategy(null);
    if (run && run.status !== "running" && run.result_id) {
      api.strategy(run.result_id)
        .then((s) => {
          setStrategy(s);
          // Opening a shared link: show the code that was analysed.
          if (s.code && s.code !== code) {
            setCode(s.code);
            setName(s.name);
          }
        })
        .catch(() => undefined);
    }
  }, [run?.status, run?.result_id]); // eslint-disable-line react-hooks/exhaustive-deps

  const submit = async () => {
    setError(null);
    try {
      const { run_id } = await api.uploadStrategy(name || "strategy", code, universe, useLlm);
      setRunId(run_id);
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "Could not start the analysis.");
    }
  };

  const onFile = async (file: File | undefined) => {
    if (!file) return;
    setCode(await file.text());
    setName(file.name.replace(/\.py$/, ""));
    setStrategy(null);
  };

  const findings: Finding[] = strategy?.findings ?? [];
  const problems = findings.filter((f) => f.severity !== "info");
  const scores = strategy?.scores;
  const report = strategy?.report;
  const running = run?.status === "running";
  const tooShort = code.trim().length < 20;
  const loadingResult = running || (run?.status === "completed" && run.result_id !== null && !strategy);

  const inputs = (
    <Card title="Strategy code"
      subtitle={<>Must define <code className="num rounded bg-inset px-1.5 py-0.5 text-xs text-ink">generate_signals(prices)</code>.</>}>
      <div className="mb-4 grid gap-4 sm:grid-cols-2">
        <Field label="Name">
          <input value={name} onChange={(e) => setName(e.target.value)} className="input w-full" />
        </Field>
        <Field label="Test universe">
          <select value={universe} onChange={(e) => setUniverse(e.target.value)} className="input w-full">
            {universes.map((u) => <option key={u}>{u}</option>)}
          </select>
        </Field>
      </div>
      <CodeEditor value={code} onChange={setCode} findings={problems} focusLine={focusLine}
        height="clamp(320px, calc(100vh - 29rem), 640px)" />
      {tooShort && <p className="m-0 mt-2 text-xs text-warn-ink">Paste a strategy of at least 20 characters to analyse it.</p>}
      <div className="mt-4 flex flex-wrap items-center gap-3">
        <Button icon={<Play size={15} aria-hidden="true" />} onClick={submit} disabled={running || tooShort}
          progress={running ? runFraction(run) : undefined}>
          {running ? "Analysing…" : "Analyse strategy"}
        </Button>
        <input ref={fileInput} type="file" accept=".py,text/x-python" className="hidden"
          onChange={(e) => onFile(e.target.files?.[0])} />
        <Button kind="secondary" icon={<Upload size={15} aria-hidden="true" />} onClick={() => fileInput.current?.click()}>
          Upload .py
        </Button>
        <label className="ml-auto flex min-h-10 cursor-pointer items-center gap-2 text-sm text-ink-2">
          <input type="checkbox" className="check" checked={useLlm} onChange={(e) => setUseLlm(e.target.checked)} />
          Include LLM review
        </label>
      </div>
      {error && <div className="mt-4"><ErrorBox message={error} /></div>}
    </Card>
  );

  const results = (
    <>
      {runError && <ErrorBox message={runError} />}

      {!run && !runError && (
        <EmptyState icon={ShieldCheck} title="No analysis yet">
          Analyse the strategy to see its trust score, the corrected Sharpe ratio, the canary tests and every
          finding with its line number.
        </EmptyState>
      )}

      {run && (
        <Card title="Workflow" aside={<StatusPill status={run.status} />}>
          <RunProgress run={run} compact />
          {run.status === "failed" && <div className="mt-4"><ErrorBox message={run.error ?? "The run failed."} /></div>}
        </Card>
      )}

      {loadingResult && <ResultSkeleton label="Analysing the strategy" />}

      {strategy && scores && report && (
        <>
          <Card title="Honest re-scoring" subtitle="The same strategy, measured the way it would have had to trade."
            className="@container">
            {/* Side by side only when this card itself is wide enough (it is narrow in two columns). */}
            <div className="grid items-start gap-4 @2xl:grid-cols-[15rem_1fr] @2xl:gap-6">
              <TrustGauge score={scores.trust_score} />
              <div className="stagger grid gap-4 sm:grid-cols-2">
                <Stat label="Sharpe as reported" value={fmtNum(scores.original_sharpe)}
                  spark={report.chart.original}
                  hint="today's members, no delay, no costs" />
                <Stat label="Sharpe, corrected" value={fmtNum(scores.corrected_sharpe)}
                  spark={report.chart.corrected}
                  delta={sharpeDelta(scores.original_sharpe, scores.corrected_sharpe)}
                  hint="point-in-time members, one-day delay, Indian costs" />
                <Stat label="Deflated Sharpe" value={fmtPct(scores.deflated_sharpe, 0)}
                  hint={scores.deflated_sharpe === null
                    ? "not computed (see notes below)"
                    : `probability it is real after ${scores.n_trials ?? 1} trial(s)`} />
                <Stat label="Overfitting probability (PBO)" value={fmtPct(scores.pbo, 0)}
                  hint={scores.pbo === null
                    ? "needs a runnable PARAM_GRID and a clean strategy"
                    : "share of splits where the in-sample winner loses"} />
              </div>
            </div>
            {(scores.deductions ?? []).length > 0 && (
              <>
                <SectionTitle>Why the score is not 100</SectionTitle>
                <ul className="m-0 list-none divide-y divide-line p-0 text-sm text-ink">
                  {scores.deductions!.map((d) => (
                    <li key={d.reason} className="flex justify-between gap-4 py-2">
                      <span>{d.reason}</span>
                      <span className="num font-semibold">−{d.points}</span>
                    </li>
                  ))}
                </ul>
              </>
            )}
            {!report.executed && (
              <div className="mt-4">
                <ErrorBox message={`The strategy was not executed: ${report.not_executed_reason}. Only static analysis is shown.`} />
              </div>
            )}
            {report.notes.length > 0 && (
              <ul className="m-0 mt-6 list-none space-y-2 rounded-lg bg-inset p-4 text-sm leading-relaxed text-ink-2">
                {report.notes.map((n) => (
                  <li key={n} className="flex gap-2.5">
                    <Info size={16} aria-hidden="true" className="mt-0.5 shrink-0 text-muted" />
                    {n}
                  </li>
                ))}
              </ul>
            )}
          </Card>

          <Card title={`Findings (${problems.length})`}
            subtitle={problems.length > 0 ? "Select a line number to jump to it in the editor." : undefined}>
            {problems.length === 0 && (
              <EmptyState icon={CircleCheck}>
                No problems were found by the static rules, the canaries or the reviewer.
              </EmptyState>
            )}
            <ul className="m-0 list-none space-y-3 p-0">
              {problems.map((f, i) => (
                <li key={i} className="relative overflow-hidden rounded-lg border border-line bg-surface py-4 pr-4 pl-5">
                  <span aria-hidden="true" className={`absolute inset-y-0 left-0 w-1 ${severityBar(f.severity)}`} />
                  <div className="flex flex-wrap items-center gap-2">
                    <SeverityTag severity={f.severity} />
                    <span className="text-sm font-semibold text-ink capitalize">{f.finding_type.replaceAll("_", " ")}</span>
                    <Tag>{f.detector === "llm" ? "LLM review" : f.detector === "canary" ? "canary test" : "static rule"}</Tag>
                    {f.confirmed
                      ? <Tag tone="good" icon={Check}>confirmed</Tag>
                      : <Tag tone="warn" icon={CircleHelp}>possible issue, unverified</Tag>}
                    {f.line_no !== null && (
                      <button type="button" onClick={() => setFocusLine(f.line_no)}
                        className="num ml-auto min-h-8 cursor-pointer rounded-md border border-line bg-surface px-2 text-xs font-medium text-primary-ink transition-colors duration-150 hover:border-primary hover:bg-primary-soft">
                        line {f.line_no}
                      </button>
                    )}
                  </div>
                  <p className="m-0 mt-2 text-sm leading-relaxed text-ink">{f.message}</p>
                  {f.evidence?.suggested_fix && (
                    <p className="m-0 mt-2 text-sm leading-relaxed text-ink-2">
                      <span className="font-semibold text-ink">Suggested fix:</span> {f.evidence.suggested_fix}
                    </p>
                  )}
                  {(f.evidence?.supported_by?.length ?? 0) > 0 && (
                    <p className="m-0 mt-2 text-xs text-muted">
                      Supported by: {(f.evidence?.supported_by ?? []).join(", ")}
                    </p>
                  )}
                </li>
              ))}
            </ul>
          </Card>

          {report.canaries.length > 0 && (
            <Card title="Canary tests"
              subtitle="Each one changes something a sound strategy should not depend on, and watches what happens.">
              <div className="grid gap-4 md:grid-cols-2">
                {report.canaries.map((c) => {
                  const st = STATUS_STYLE[c.status];
                  const bars = canaryBars(c);
                  const noise = c.name === "noise" && typeof c.metrics.mean_sharpe_on_noise === "number"
                    ? (c.metrics.mean_sharpe_on_noise as number) : null;
                  return (
                    <div key={c.name} className="rounded-lg border border-line bg-inset p-4">
                      <div className="flex items-center justify-between gap-2">
                        <h3 className="m-0 text-sm font-semibold text-ink">{CANARY_TITLES[c.name] ?? c.name}</h3>
                        <span className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-xs font-semibold ${st.cls}`}>
                          <st.Icon size={12} aria-hidden="true" />
                          {st.label}
                        </span>
                      </div>
                      <p className="m-0 mt-2 text-sm leading-relaxed text-ink-2">{c.summary}</p>
                      {bars && <div className="mt-2"><PairBars items={bars.items} unit={bars.unit} digits={bars.digits} /></div>}
                      {noise !== null && (
                        <p className="m-0 mt-2 text-sm text-ink">
                          Average Sharpe on random walks: <strong className="num">{fmtNum(noise)}</strong>
                          <span className="text-muted"> (a sound strategy is near 0)</span>
                        </p>
                      )}
                    </div>
                  );
                })}
              </div>
            </Card>
          )}

          {report.chart.dates.length > 0 && (
            <Card title="Growth of 1: as reported versus corrected">
              <CumulativeChart dates={report.chart.dates} caption="Reported versus corrected growth"
                series={[
                  { name: "As reported", values: report.chart.original ?? [] },
                  { name: "Corrected", values: report.chart.corrected ?? [] },
                ]} />
            </Card>
          )}
        </>
      )}
    </>
  );

  return (
    <div className="space-y-8">
      <PageHeader eyebrow="Module B" title="Backtest Critic">
        Paste or upload a strategy. It is analysed statically, run in a sandbox against canary tests, and
        re-scored without the bugs.
      </PageHeader>
      <TwoColumn wideLeft left={inputs} right={results} />
    </div>
  );
}
