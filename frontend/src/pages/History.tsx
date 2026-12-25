import { Check, RefreshCw, TriangleAlert } from "lucide-react";
import { useEffect, useState } from "react";

import { api, ApiError, fmtDate, fmtDateTime, fmtNum, fmtP, type Hypothesis, type Strategy } from "../api";
import {
  Button, Card, EmptyState, ErrorBox, PageHeader, SkeletonLines, SortTh, Spinner, Stat, Tag, useSort, VerdictBadge,
} from "../components/ui";

const MODULE_NAME: Record<string, string> = { A: "Hypothesis Verifier", B: "Backtest Critic", C: "Stock Lens" };

// Sorting only reorders rows the API returned. Verdicts sort by strength of the decision.
const VERDICT_ORDER: Record<string, number> = { supported: 0, inconclusive: 1, rejected: 2 };
// eslint-disable-next-line @typescript-eslint/no-explicit-any
type LedgerEntry = Record<string, any>;
const LEDGER_SORT = {
  id: (e: LedgerEntry) => e.hypothesis_id as number,
  claim: (e: LedgerEntry) => e.raw_claim as string,
  raw: (e: LedgerEntry) => e.p_value as number | null,
  adj: (e: LedgerEntry) => e.adjusted_p_now as number | null,
};
const HYP_SORT = {
  claim: (h: Hypothesis) => h.raw_claim,
  module: (h: Hypothesis) => h.module,
  verdict: (h: Hypothesis) => (h.verdict ? VERDICT_ORDER[h.verdict.verdict] : null),
  when: (h: Hypothesis) => h.created_at,
};
const STRATEGY_SORT = {
  name: (s: Strategy) => s.name,
  trust: (s: Strategy) => s.scores?.trust_score ?? null,
  corrected: (s: Strategy) => s.scores?.corrected_sharpe ?? null,
};
const NO_ENTRIES: LedgerEntry[] = [];

export default function History() {
  const [hyps, setHyps] = useState<Hypothesis[]>([]);
  const [strategies, setStrategies] = useState<Strategy[]>([]);
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const [ledger, setLedger] = useState<Record<string, any> | null>(null);
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const [watch, setWatch] = useState<Record<string, any> | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [loaded, setLoaded] = useState(false);
  const ledgerRows = useSort<LedgerEntry>(ledger?.entries ?? NO_ENTRIES, LEDGER_SORT);
  const hypRows = useSort(hyps, HYP_SORT);
  const strategyRows = useSort(strategies, STRATEGY_SORT);

  const load = () =>
    Promise.all([api.hypotheses(), api.strategies(), api.ledger(), api.watchlist()])
      .then(([h, s, l, w]) => {
        setHyps(h);
        setStrategies(s);
        setLedger(l);
        setWatch(w);
      })
      .catch((e) => setError(e instanceof ApiError ? e.message : "Could not load the history."))
      .finally(() => setLoaded(true));

  useEffect(() => {
    load();
  }, []);

  const recheck = async () => {
    setBusy(true);
    try {
      await api.runWatchlist();
      await load();
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "The re-check failed.");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-8">
      <PageHeader eyebrow="Record" title="History">
        Every claim ever tested stays on record. The more that are tested, the stronger the evidence a
        new claim needs.
      </PageHeader>
      {error && <ErrorBox message={error} />}

      {!loaded && (
        <Card title="False-discovery ledger">
          <SkeletonLines rows={4} />
        </Card>
      )}

      {ledger && (
        <Card title="False-discovery ledger"
          subtitle="Testing many claims guarantees some “significant” results by chance. Each p-value is adjusted (Benjamini–Hochberg) for the whole ledger, so adjusted values can rise as more claims are tested.">
          <div className="stagger grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <Stat label="Hypotheses tested" value={ledger.n_tested} size="lg" />
            <Stat label="Raw p below 0.05" value={ledger["n_raw_p_below_0.05"]} />
            <Stat label="Still below 0.05 after correction" value={ledger["n_adjusted_p_below_0.05"]} />
            <Stat label="Expected by luck alone" value={ledger["expected_false_positives_at_0.05_if_all_null"]}
              hint="if every tested claim were false" />
          </div>
          {ledger.entries.length > 0 ? (
            <div className="tbl-wrap mt-6 max-h-96">
              <table className="tbl">
                <thead>
                  <tr>
                    <SortTh label="#" sortKey="id" sort={ledgerRows.sort} onSort={ledgerRows.toggle} num />
                    <SortTh label="Claim" sortKey="claim" sort={ledgerRows.sort} onSort={ledgerRows.toggle} />
                    <SortTh label="Raw p" sortKey="raw" sort={ledgerRows.sort} onSort={ledgerRows.toggle} num />
                    <SortTh label="Adjusted p now" sortKey="adj" sort={ledgerRows.sort} onSort={ledgerRows.toggle} num />
                  </tr>
                </thead>
                <tbody>
                  {ledgerRows.rows.map((e, i) => (
                    <tr key={e.hypothesis_id ?? i}>
                      <td className="num text-muted">{e.hypothesis_id}</td>
                      <td className="text-ink">{e.raw_claim}</td>
                      <td className="num text-ink-2">{fmtP(e.p_value)}</td>
                      <td className="num font-semibold text-ink">{fmtP(e.adjusted_p_now)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="mt-6"><EmptyState>The ledger is empty: no hypothesis has been tested yet.</EmptyState></div>
          )}
        </Card>
      )}

      {watch && (
        <Card title="Watchlist" subtitle="Do supported claims still hold on newer data?"
          aside={
            <Button kind="secondary" onClick={recheck} disabled={busy}
              icon={busy ? <Spinner /> : <RefreshCw size={15} aria-hidden="true" />}>
              {busy ? "Re-testing…" : "Re-test now"}
            </Button>
          }>
          {watch.n_watched === 0 ? (
            <EmptyState>
              No supported claims have been re-tested yet. The worker does this after each daily data update.
            </EmptyState>
          ) : (
            <ul className="m-0 list-none space-y-3 p-0">
              {/* eslint-disable-next-line @typescript-eslint/no-explicit-any */}
              {watch.checks.map((c: any) => (
                <li key={c.hypothesis_id} className="rounded-lg border border-line bg-inset px-4 py-3 text-sm">
                  <div className="flex flex-wrap items-center gap-2.5">
                    {c.weakened
                      ? <Tag tone="warn" icon={TriangleAlert}>evidence weakened</Tag>
                      : <Tag tone="good" icon={Check}>still holds</Tag>}
                    <span className="font-medium text-ink">{c.claim}</span>
                  </div>
                  <p className="m-0 mt-2 text-xs leading-relaxed text-muted">
                    {c.reason}. Test statistic <span className="num text-ink-2">{fmtNum(c.stat_then)}</span> →{" "}
                    <span className="num text-ink-2">{fmtNum(c.stat_now)}</span>; data through {fmtDate(c.data_through)};
                    checked {fmtDateTime(c.checked_at)}.
                  </p>
                </li>
              ))}
            </ul>
          )}
        </Card>
      )}

      {loaded && (
        <Card title="Tested claims" aside={<span className="num text-sm text-muted">{hyps.length}</span>}>
          {hyps.length === 0 ? (
            <EmptyState>Nothing has been tested yet.</EmptyState>
          ) : (
            <div className="tbl-wrap max-h-[40rem]">
              <table className="tbl">
                <thead>
                  <tr>
                    <SortTh label="Claim" sortKey="claim" sort={hypRows.sort} onSort={hypRows.toggle} />
                    <SortTh label="Module" sortKey="module" sort={hypRows.sort} onSort={hypRows.toggle} />
                    <SortTh label="Verdict" sortKey="verdict" sort={hypRows.sort} onSort={hypRows.toggle} />
                    <SortTh label="When" sortKey="when" sort={hypRows.sort} onSort={hypRows.toggle} num />
                  </tr>
                </thead>
                <tbody>
                  {hypRows.rows.map((h) => (
                    <tr key={h.id}>
                      <td className="text-ink">
                        {h.raw_claim}
                        {h.symbol && <span className="ml-2"><Tag>{h.symbol}</Tag></span>}
                      </td>
                      <td className="whitespace-nowrap text-muted">{MODULE_NAME[h.module] ?? h.module}</td>
                      <td>
                        {h.verdict ? <VerdictBadge verdict={h.verdict.verdict} /> : <span className="text-muted">{h.status}</span>}
                      </td>
                      <td className="num text-muted">{fmtDateTime(h.created_at)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Card>
      )}

      {loaded && (
        <Card title="Reviewed strategies" aside={<span className="num text-sm text-muted">{strategies.length}</span>}>
          {strategies.length === 0 ? (
            <EmptyState>No strategy has been reviewed yet.</EmptyState>
          ) : (
            <div className="tbl-wrap">
              <table className="tbl">
                <thead>
                  <tr>
                    <SortTh label="Strategy" sortKey="name" sort={strategyRows.sort} onSort={strategyRows.toggle} />
                    <SortTh label="Trust score" sortKey="trust" sort={strategyRows.sort} onSort={strategyRows.toggle} num />
                    <SortTh label="Sharpe: reported → corrected" sortKey="corrected" sort={strategyRows.sort}
                      onSort={strategyRows.toggle} num />
                  </tr>
                </thead>
                <tbody>
                  {strategyRows.rows.map((s) => (
                    <tr key={s.id}>
                      <td className="font-medium text-ink">{s.name}</td>
                      <td className="num text-ink">{s.scores ? fmtNum(s.scores.trust_score, 0) : "–"}</td>
                      <td className="num text-ink">
                        {s.scores ? `${fmtNum(s.scores.original_sharpe)} → ${fmtNum(s.scores.corrected_sharpe)}` : "–"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Card>
      )}
    </div>
  );
}
