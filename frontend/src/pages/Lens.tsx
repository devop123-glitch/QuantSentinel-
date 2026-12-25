import { ArrowRight, ChartLine, Play, Search } from "lucide-react";
import { useEffect, useState } from "react";
import { useNavigate, useParams, useSearchParams } from "react-router-dom";

import {
  api, ApiError, fmtDate, fmtNum, fmtP, fmtPct, type Hypothesis, type LensClaim, type StockProfile,
} from "../api";
import { CarChart, PlaceboChart, PriceChart, RollingBetaChart } from "../components/charts";
import { RunProgress, runFraction, useRun } from "../components/RunProgress";
import {
  Button, Card, DecisionBanner, EmptyState, ErrorBox, Hypotheses, PageHeader, Prose, ResultSkeleton, RuleList,
  SectionTitle, SkeletonLines, SortTh, Stat, StatusPill, Tag, TwoColumn, useSort, VerdictBadge,
} from "../components/ui";

// Sorting reorders the claims the API returned; verdicts sort by strength of the decision.
const VERDICT_ORDER: Record<string, number> = { supported: 0, inconclusive: 1, rejected: 2 };
const CLAIM_SORT = {
  claim: (c: LensClaim) => c.claim,
  test: (c: LensClaim) => c.test_type,
  verdict: (c: LensClaim) => (c.verdict ? VERDICT_ORDER[c.verdict] : null),
  p: (c: LensClaim) => c.adjusted_p,
};

const SOURCE_LABEL: Record<string, string> = { user: "your claim", news: "from news", template: "standard check" };
const TEST_LABEL: Record<string, string> = {
  event_study: "event study", factor_regression: "factor regression",
  macro_sensitivity: "macro sensitivity", rolling_beta: "market beta",
};

export default function Lens() {
  const { symbol } = useParams();
  const navigate = useNavigate();
  const [query, setQuery] = useState("");
  const [hits, setHits] = useState<{ symbol: string; name: string | null; industry: string | null }[]>([]);
  const [profile, setProfile] = useState<StockProfile | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [claimsText, setClaimsText] = useState("");
  const [useNews, setUseNews] = useState(true);
  const [useTemplates, setUseTemplates] = useState(true);
  const [params, setParams] = useSearchParams();
  const runId = params.get("run");
  const claimParam = params.get("claim");
  const setRunId = (id: string | null) => setParams(id ? { run: id } : {});
  const [selected, setSelected] = useState<Hypothesis | null>(null);
  const { run, error: runError } = useRun(runId);

  // Stock search (debounced).
  useEffect(() => {
    if (query.trim().length < 1) {
      setHits([]);
      return;
    }
    const t = window.setTimeout(() => {
      api.searchStocks(query.trim()).then(setHits).catch(() => setHits([]));
    }, 200);
    return () => window.clearTimeout(t);
  }, [query]);

  useEffect(() => {
    setProfile(null);
    setSelected(null);
    setError(null);
    if (!symbol) return;
    api.stock(symbol).then(setProfile)
      .catch((e) => setError(e instanceof ApiError ? e.message : "Could not load the stock."));
  }, [symbol]);

  const start = async () => {
    if (!symbol) return;
    setError(null);
    const claims = claimsText.split("\n").map((c) => c.trim()).filter(Boolean).slice(0, 5);
    try {
      const { run_id } = await api.startLens(symbol, claims, useNews, useTemplates);
      setRunId(run_id);
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "Could not start the Stock Lens.");
    }
  };

  const report = run?.status === "completed" ? run.result?.report : null;
  const claims: LensClaim[] = report?.claims ?? [];
  const sorted = useSort(claims, CLAIM_SORT);
  const openClaim = (c: LensClaim) =>
    setParams(runId ? { run: runId, claim: String(c.hypothesis_id) } : { claim: String(c.hypothesis_id) });

  // The selected claim lives in the URL too (&claim=...), so its evidence can be linked to.
  useEffect(() => {
    if (!claimParam) {
      setSelected(null);
      return;
    }
    api.hypothesis(Number(claimParam)).then(setSelected).catch(() => setSelected(null));
  }, [claimParam]);

  const running = run?.status === "running";
  const nothingToTest = !useTemplates && !useNews && claimsText.trim().length === 0;

  const inputs = (
    <>
      <Card title="Stock">
        <label htmlFor="stock-search" className="sr-only">Find a stock</label>
        <div className="relative">
          <Search size={16} aria-hidden="true"
            className="pointer-events-none absolute top-1/2 left-3 -translate-y-1/2 text-muted" />
          <input id="stock-search" value={query} onChange={(e) => setQuery(e.target.value)} autoComplete="off"
            placeholder="Symbol or company name, e.g. TCS" className="input w-full pl-9" />
        </div>
        {hits.length > 0 && (
          <ul className="m-0 mt-2 max-h-64 list-none overflow-y-auto rounded-lg border border-line p-1">
            {hits.slice(0, 12).map((h) => (
              <li key={h.symbol}>
                <button type="button"
                  onClick={() => {
                    setQuery("");
                    navigate(`/lens/${h.symbol}`);
                  }}
                  className="group flex min-h-10 w-full cursor-pointer items-center gap-3 rounded-md px-3 text-left text-sm transition-colors duration-150 hover:bg-elevated">
                  <span className="num w-24 shrink-0 font-semibold text-ink">{h.symbol}</span>
                  <span className="min-w-0 flex-1 truncate text-muted">{h.name}</span>
                  <ArrowRight size={14} aria-hidden="true" className="text-muted opacity-0 group-hover:opacity-100" />
                </button>
              </li>
            ))}
          </ul>
        )}
        {symbol && !profile && !error && <div className="mt-4"><SkeletonLines rows={2} /></div>}
        {profile && (
          <div className="mt-4 border-t border-line pt-4">
            <p className="num m-0 inline-flex items-center gap-1.5 rounded border border-primary-line bg-primary-soft px-1.5 py-0.5 text-xs font-semibold text-primary-ink">
              NSE: {profile.symbol}
            </p>
            <h2 className="m-0 mt-1 text-xl leading-snug font-semibold text-ink">{profile.name ?? profile.symbol}</h2>
            <div className="mt-3 flex flex-wrap gap-1.5">
              {profile.industry && <Tag>{profile.industry}</Tag>}
              {profile.sector_index && <Tag>sector index: {profile.sector_index}</Tag>}
              {profile.index_memberships.map((m) => <Tag key={m} tone="primary">{m} member</Tag>)}
            </div>
            <p className="m-0 mt-3 text-xs text-muted">
              Data through <span className="text-ink-2">{fmtDate(profile.data_through)}</span>
            </p>
          </div>
        )}
      </Card>

      {profile && (
        <Card title="Claims to test">
          <label htmlFor="claims" className="mb-1.5 block text-xs font-medium text-muted">
            Your own claims about {profile.symbol} (optional, one per line, up to five)
          </label>
          <textarea id="claims" value={claimsText} onChange={(e) => setClaimsText(e.target.value)} rows={3}
            placeholder={`e.g. ${profile.symbol} is a defensive stock\n${profile.symbol} rallies after it beats earnings estimates`}
            className="input w-full resize-y leading-relaxed" />
          <div className="mt-4 space-y-3 text-sm text-ink-2">
            <label className="flex cursor-pointer items-start gap-2.5">
              <input type="checkbox" className="check mt-0.5" checked={useTemplates}
                onChange={(e) => setUseTemplates(e.target.checked)} />
              <span>Standard checks <span className="text-muted">(earnings reaction, beta, sector, VIX, USD/INR)</span></span>
            </label>
            <label className="flex cursor-pointer items-start gap-2.5">
              <input type="checkbox" className="check mt-0.5" checked={useNews}
                onChange={(e) => setUseNews(e.target.checked)} />
              <span>
                Claims suggested by recent headlines <span className="num text-muted">({profile.news.length})</span>
              </span>
            </label>
          </div>
          {nothingToTest && (
            <p className="m-0 mt-3 text-xs text-warn-ink">Add a claim or tick one of the boxes: there is nothing to test yet.</p>
          )}
          <div className="mt-5">
            <Button icon={<Play size={15} aria-hidden="true" />} onClick={start} disabled={running || nothingToTest}
              progress={running ? runFraction(run) : undefined}>
              {running ? "Testing…" : "Run Stock Lens"}
            </Button>
          </div>
        </Card>
      )}

      {run && (
        <Card title="Workflow" aside={<StatusPill status={run.status} />}>
          <RunProgress run={run} />
        </Card>
      )}
    </>
  );

  const results = (
    <>
      {error && <ErrorBox message={error} />}
      {runError && <ErrorBox message={runError} />}

      {!symbol && (
        <EmptyState icon={ChartLine} title="Pick a stock to begin">
          Search on the left. You will see its price history with earnings dates, then a report card of every
          claim tested on it.
        </EmptyState>
      )}

      {symbol && !profile && !error && <ResultSkeleton label="Loading the stock" />}

      {profile && (
        <Card title="Price history" subtitle="Adjusted close, with each earnings announcement marked.">
          {profile.prices.length > 0
            ? <PriceChart prices={profile.prices} earnings={profile.earnings} />
            : <EmptyState>No price history has been ingested for this stock.</EmptyState>}
        </Card>
      )}

      {run?.status === "failed" && <ErrorBox message={run.error ?? "The run failed."} />}
      {running && <ResultSkeleton label="Testing the claims" />}

      {report && (
        <Card title="Report card"
          aside={<span className="text-xs text-muted">data through {fmtDate(report.data_freshness)}</span>}>
          <div className="mb-4 grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <Stat label="Claims" value={report.n_claims} hint={`${report.n_tested} tested`} />
            <Stat label="Supported" value={report.verdict_counts.supported} />
            <Stat label="Rejected" value={report.verdict_counts.rejected} />
            <Stat label="Inconclusive" value={report.verdict_counts.inconclusive} />
          </div>
          {claims.length === 0 ? (
            <EmptyState>No claim could be turned into a test.</EmptyState>
          ) : (
            <div className="tbl-wrap">
              <table className="tbl">
                <thead>
                  <tr>
                    <SortTh label="Claim" sortKey="claim" sort={sorted.sort} onSort={sorted.toggle} />
                    <SortTh label="Test" sortKey="test" sort={sorted.sort} onSort={sorted.toggle} />
                    <SortTh label="Verdict" sortKey="verdict" sort={sorted.sort} onSort={sorted.toggle} />
                    <SortTh label="Adjusted p" sortKey="p" sort={sorted.sort} onSort={sorted.toggle} num />
                    <th><span className="sr-only">Details</span></th>
                  </tr>
                </thead>
                <tbody>
                  {sorted.rows.map((c) => (
                    <tr key={c.hypothesis_id}
                      className={claimParam === String(c.hypothesis_id) ? "[&>td]:bg-primary-soft" : ""}>
                      <td className="text-ink">
                        <span className="leading-snug">{c.claim}</span>
                        <div className="mt-1.5"><Tag>{SOURCE_LABEL[c.source]}</Tag></div>
                        {c.problems.length > 0 && <div className="mt-1.5 text-xs text-muted">{c.problems.join("; ")}</div>}
                      </td>
                      <td className="whitespace-nowrap text-muted">{c.test_type ? TEST_LABEL[c.test_type] : "–"}</td>
                      <td><VerdictBadge verdict={c.verdict} /></td>
                      <td className="num text-ink">{fmtP(c.adjusted_p)}</td>
                      <td className="text-right">
                        {c.verdict && (
                          <button type="button" onClick={() => openClaim(c)}
                            className="inline-flex min-h-8 cursor-pointer items-center gap-1 rounded-md px-2 text-sm font-semibold whitespace-nowrap text-primary-ink transition-colors duration-150 hover:bg-primary-soft">
                            Evidence <ArrowRight size={14} aria-hidden="true" />
                          </button>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Card>
      )}

      {selected && selected.results && selected.verdict && <ClaimEvidence hyp={selected} />}
    </>
  );

  return (
    <div className="space-y-8">
      <PageHeader eyebrow="Module C" title="Stock Lens">
        Pick a stock. Claims about it are tested on its own history; headlines only suggest what to test.
      </PageHeader>
      <TwoColumn left={inputs} right={results} />
    </div>
  );
}

function ClaimEvidence({ hyp }: { hyp: Hypothesis }) {
  const res = hyp.results!;
  const isEvent = res.test_type === "event_study";
  const target = String(res.target).replaceAll("_", " ");
  return (
    <>
      <DecisionBanner verdict={hyp.verdict!.verdict} claim={hyp.raw_claim} reasons={hyp.verdict!.reasons} />
      <Card title="Evidence">
        {isEvent ? (
          <>
            <Hypotheses h0="mean abnormal return = 0" h1="mean abnormal return ≠ 0"
              note="Measured around the events, against what the market alone would explain. A supported verdict also requires the claimed sign and a placebo test on random dates." />
            <div className="mt-4 grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
              <Stat label="Events used" value={res.n_events} hint={res.event} />
              <Stat label="Mean abnormal return" value={fmtPct(res.mean_car, 2)}
                spark={res.caar_path?.map((p: { caar: number }) => p.caar)}
                hint={`days ${res.window.ev_start} to ${res.window.ev_end}`} />
              <Stat label="BMP test statistic" value={fmtNum(res.bmp_t)}
                hint={<>p = <span className="num">{fmtP(res.bmp_p)}</span></>} />
              <Stat label="Placebo p-value" value={fmtP(res.placebo?.p_value)}
                hint={`${res.placebo?.n_draws ?? 0} sets of random dates`} />
            </div>
            <SectionTitle>Average abnormal return around the events</SectionTitle>
            <CarChart path={res.caar_path} />
            {res.placebo?.histogram && (
              <>
                <SectionTitle>Is that unusual? The same calculation on random dates</SectionTitle>
                <PlaceboChart histogram={res.placebo.histogram} actual={res.mean_car} />
              </>
            )}
          </>
        ) : (
          <>
            <Hypotheses h0={`β = ${res.null_value}`} h1={`β ≠ ${res.null_value}`}
              note={`β is the stock's exposure to ${target}. A supported verdict also requires the estimate to lie on the claimed side.`} />
            <div className="mt-4 grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
              <Stat label={`Exposure to ${target}`} value={fmtNum(res.estimate, 3)}
                spark={res.rolling_path?.map((p: { beta: number }) => p.beta)}
                hint={<>standard error <span className="num">{fmtNum(res.std_error, 3)}</span></>} />
              <Stat label="t-statistic" value={fmtNum(res.t_stat)}
                hint={<>p = <span className="num">{fmtP(res.p_value)}</span></>} />
              <Stat label="Daily observations" value={res.n_obs} hint={`${fmtDate(res.start)} to ${fmtDate(res.end)}`} />
              <Stat label="R²" value={fmtPct(res.r_squared, 0)}
                hint={res.controls?.length ? `controls: ${res.controls.join(", ")}` : "no controls"} />
            </div>
            {res.rolling_path && (
              <>
                <SectionTitle>Market beta over time ({res.rolling.window}-session window)</SectionTitle>
                <RollingBetaChart path={res.rolling_path} nullValue={res.null_value} />
              </>
            )}
          </>
        )}
        <SectionTitle>Verdict rules</SectionTitle>
        <RuleList reasons={hyp.verdict!.reasons} />
        {hyp.explanation && (
          <>
            <SectionTitle>In plain language</SectionTitle>
            <Prose text={hyp.explanation} />
            <p className="m-0 mt-3 text-xs text-muted">Written by {hyp.llm_model}; every number checked against the results.</p>
          </>
        )}
      </Card>
    </>
  );
}
