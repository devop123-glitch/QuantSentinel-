// Typed client for the H₀ API. All requests go to /api on the same origin; the dev server
// (or nginx in Docker) forwards them to FastAPI and adds the API key there.

export type Verdict = "supported" | "rejected" | "inconclusive";

export interface Reason {
  code: string;
  passed: boolean;
  detail: string;
}

export interface VerdictInfo {
  verdict: Verdict;
  raw_p: number | null;
  adjusted_p: number | null;
  rules_version: string;
  reasons: Reason[];
}

export interface RunEvent {
  node: string;
  detail: string;
  at: string;
}

export interface RunStatus {
  id: string;
  module: "A" | "B" | "C";
  status: "running" | "awaiting_clarification" | "completed" | "failed";
  current_node: string | null;
  events: RunEvent[];
  question: string | null;
  result_id: number | null;
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  result: Record<string, any> | null;
  error: string | null;
  input: Record<string, unknown>;
  created_at: string | null;
}

export interface TestRow {
  test_name: string;
  statistic: number | null;
  p_value: number | null;
  ci_low: number | null;
  ci_high: number | null;
}

export interface Hypothesis {
  id: number;
  module: string;
  symbol: string | null;
  raw_claim: string;
  claim_source: string | null;
  status: string;
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  spec: Record<string, any> | null;
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  results: Record<string, any> | null;
  verdict: VerdictInfo | null;
  explanation: string | null;
  llm_model: string | null;
  created_at: string | null;
  tests?: TestRow[];
  disclaimer?: string;
}

export interface Finding {
  finding_type: string;
  rule: string | null;
  severity: "critical" | "high" | "medium" | "low" | "info";
  line_no: number | null;
  message: string | null;
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  evidence: Record<string, any> | null;
  confirmed: boolean;
  detector: "static" | "canary" | "llm";
}

export interface Canary {
  name: string;
  status: "pass" | "fail" | "skipped" | "error";
  finding_type: string;
  summary: string;
  metrics: Record<string, number | string | null | number[]>;
}

export interface Strategy {
  id: number;
  name: string;
  code: string;
  findings: Finding[];
  scores: {
    original_sharpe: number | null;
    corrected_sharpe: number | null;
    deflated_sharpe: number | null;
    pbo: number | null;
    in_sample_sharpe?: number | null;
    out_of_sample_sharpe?: number | null;
    n_trials?: number | null;
    trust_score: number;
    deductions?: { reason: string; points: number }[];
  } | null;
  report: {
    executed: boolean;
    not_executed_reason: string | null;
    canaries: Canary[];
    chart: { dates: string[]; original?: (number | null)[]; corrected?: (number | null)[] };
    notes: string[];
    eval_start: string | null;
    universe: { name: string };
  } | null;
}

export interface StockProfile {
  symbol: string;
  name: string | null;
  industry: string | null;
  sector_index: string | null;
  index_memberships: string[];
  data_through: string | null;
  prices: { date: string; close: number }[];
  earnings: { date: string; eps: number | null; eps_estimate: number | null; surprise_pct: number | null }[];
  news: { published_at: string; headline: string; url: string; source: string }[];
}

export interface LensClaim {
  hypothesis_id: number;
  source: "user" | "news" | "template";
  claim: string;
  test_type: string | null;
  status: string;
  verdict: Verdict | null;
  raw_p: number | null;
  adjusted_p: number | null;
  explanation: string | null;
  problems: string[];
}

export class ApiError extends Error {
  constructor(public status: number, public code: string, message: string) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let resp: Response;
  try {
    resp = await fetch(`/api${path}`, {
      ...init,
      headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
    });
  } catch {
    throw new ApiError(0, "network", "Cannot reach the H₀ API. Is the backend running?");
  }
  if (!resp.ok) {
    const body = await resp.json().catch(() => null);
    const err = body?.error;
    throw new ApiError(resp.status, err?.code ?? "error", err?.message ?? `HTTP ${resp.status}`);
  }
  return (await resp.json()) as T;
}

const post = <T>(path: string, body: unknown) =>
  request<T>(path, { method: "POST", body: JSON.stringify(body) });

export const api = {
  health: () => request<{ status: string; database: string; version: string }>("/health"),
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  meta: () => request<Record<string, any>>("/meta"),
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  freshness: () => request<Record<string, any>>("/data/freshness"),
  startHypothesis: (claim: string, spec?: Record<string, unknown>) =>
    post<{ run_id: string }>("/hypotheses", spec ? { claim, spec } : { claim }),
  clarify: (runId: string, answer: string) =>
    post<{ run_id: string }>(`/hypotheses/${runId}/clarify`, { answer }),
  hypothesis: (id: number) => request<Hypothesis>(`/hypotheses/${id}`),
  hypotheses: () => request<Hypothesis[]>("/hypotheses"),
  run: (id: string) => request<RunStatus>(`/runs/${id}/status`),
  runs: () => request<RunStatus[]>("/runs"),
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  ledger: () => request<Record<string, any>>("/history/ledger"),
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  watchlist: () => request<Record<string, any>>("/watchlist"),
  runWatchlist: () => post<{ rechecked: number; weakened: number }>("/watchlist/run", {}),
  uploadStrategy: (name: string, code: string, universe: string, useLlm: boolean) =>
    post<{ run_id: string }>("/strategies", { name, code, universe, use_llm_review: useLlm }),
  strategy: (id: number) => request<Strategy>(`/strategies/${id}`),
  strategies: () => request<Strategy[]>("/strategies"),
  searchStocks: (q: string) =>
    request<{ symbol: string; name: string | null; industry: string | null }[]>(
      `/stocks/search?q=${encodeURIComponent(q)}`,
    ),
  stock: (symbol: string) => request<StockProfile>(`/stocks/${encodeURIComponent(symbol)}`),
  startLens: (symbol: string, claims: string[], useNews: boolean, useTemplates: boolean) =>
    post<{ run_id: string }>(`/stocks/${encodeURIComponent(symbol)}/lens`, {
      claims,
      use_news: useNews,
      use_templates: useTemplates,
    }),
};

// ---------------------------------------------------------------- formatting helpers

export const fmtPct = (x: number | null | undefined, digits = 1) =>
  x === null || x === undefined || Number.isNaN(x) ? "–" : `${(x * 100).toFixed(digits)}%`;

export const fmtNum = (x: number | null | undefined, digits = 2) =>
  x === null || x === undefined || Number.isNaN(x) ? "–" : x.toFixed(digits);

export const fmtP = (p: number | null | undefined) => {
  if (p === null || p === undefined || Number.isNaN(p)) return "–";
  return p < 0.0001 ? "< 0.0001" : p.toFixed(4);
};

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

/** "2026-11-11" -> "11 Nov 2026". A calendar date has no time zone, so none is applied. */
export const fmtDate = (iso: string | null | undefined) => {
  if (!iso) return "–";
  const m = /^(\d{4})-(\d{2})-(\d{2})/.exec(iso);
  return m ? `${Number(m[3])} ${MONTHS[Number(m[2]) - 1]} ${m[1]}` : iso;
};

/** A timestamp (the API sends an offset) -> the viewer's local time, "14 Nov 2026, 11:51". */
export const fmtDateTime = (iso: string | null | undefined) => {
  if (!iso) return "–";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return "–";
  const two = (n: number) => String(n).padStart(2, "0");
  return `${d.getDate()} ${MONTHS[d.getMonth()]} ${d.getFullYear()}, ${two(d.getHours())}:${two(d.getMinutes())}`;
};
