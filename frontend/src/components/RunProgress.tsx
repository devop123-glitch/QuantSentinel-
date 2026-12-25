import { Check } from "lucide-react";
import { useEffect, useRef, useState } from "react";

import { api, ApiError, type RunStatus } from "../api";
import { Spinner } from "./ui";

/** Poll a run once a second until it finishes, fails or needs clarification. */
export function useRun(runId: string | null) {
  const [run, setRun] = useState<RunStatus | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [tick, setTick] = useState(0);
  const timer = useRef<number | undefined>(undefined);

  useEffect(() => {
    setRun(null);
    setError(null);
    if (!runId) return;
    let cancelled = false;
    const poll = async () => {
      try {
        const r = await api.run(runId);
        if (cancelled) return;
        setRun(r);
        if (r.status === "running") timer.current = window.setTimeout(poll, 1000);
      } catch (e) {
        if (!cancelled) setError(e instanceof ApiError ? e.message : "Could not load the run status.");
      }
    };
    poll();
    return () => {
      cancelled = true;
      window.clearTimeout(timer.current);
    };
  }, [runId, tick]);

  return { run, error, refresh: () => setTick((t) => t + 1) };
}

const LABELS: Record<string, string> = {
  formalize: "Formalise the claim (LLM)",
  clarify: "Ask for clarification",
  audit_spec: "Audit the specification",
  run_tests: "Run statistical tests",
  apply_verdict: "Apply verdict rules + FDR",
  explain: "Write the explanation (LLM)",
  grounding_check: "Check every number in the text",
  persist: "Save results",
  fail: "Stop",
  ingest_code: "Read the code",
  static_scan: "Static analysis (AST rules)",
  sandbox_run: "Run in the sandbox",
  canary_tests: "Canary tests",
  overfit_analysis: "Overfitting analysis",
  llm_review: "LLM code review",
  verify_llm_claims: "Verify the LLM's claims",
  rescore: "Re-score honestly",
  load_stock_context: "Load stock data",
  generate_claims: "Collect claims (user, news, templates)",
};

const PIPELINES: Record<string, string[]> = {
  A: ["formalize", "audit_spec", "run_tests", "apply_verdict", "explain", "grounding_check", "persist"],
  B: [
    "ingest_code", "static_scan", "sandbox_run", "canary_tests", "overfit_analysis", "llm_review",
    "verify_llm_claims", "rescore", "persist",
  ],
  C: [
    "load_stock_context", "generate_claims", "formalize", "audit_spec", "run_tests", "apply_verdict",
    "explain", "grounding_check", "persist",
  ],
};

/** Share of the module's workflow steps the backend has reported (for a progress bar). This
 *  counts steps; it is not a statistic. */
export function runFraction(run: Pick<RunStatus, "module" | "events"> | null): number | undefined {
  if (!run) return undefined;
  const steps = PIPELINES[run.module] ?? [];
  if (steps.length === 0) return undefined;
  const done = new Set(run.events.map((e) => e.node));
  return steps.filter((s) => done.has(s)).length / steps.length;
}

/** The workflow as a vertical stepper: each node is ticked off as the backend reports it. */
export function RunProgress({
  run, compact,
}: {
  run: Pick<RunStatus, "module" | "events" | "status">;
  /** Two columns without the connecting line, for places where height is scarce. */
  compact?: boolean;
}) {
  const done = new Set(run.events.map((e) => e.node));
  const counts = run.events.reduce<Record<string, number>>((acc, e) => {
    acc[e.node] = (acc[e.node] ?? 0) + 1;
    return acc;
  }, {});
  const steps = PIPELINES[run.module] ?? [];
  const finished = run.status === "completed" || run.status === "failed";
  const nextIndex = steps.findIndex((s) => !done.has(s));
  const nDone = steps.filter((s) => done.has(s)).length;
  return (
    <div>
      <div className="mb-4 flex items-center gap-3">
        <p className="m-0 shrink-0 text-xs font-medium text-muted">
          <span className="num text-ink">{nDone}</span> of <span className="num text-ink">{steps.length}</span> steps
        </p>
        <span aria-hidden="true" className="h-1 flex-1 overflow-hidden rounded-full bg-line">
          <span className="block h-full rounded-full bg-primary transition-[width] duration-300 ease-out"
            style={{ width: `${steps.length ? (nDone / steps.length) * 100 : 0}%` }} />
        </span>
      </div>
      <ol className={`m-0 list-none p-0 text-sm ${compact ? "grid gap-x-6 sm:grid-cols-2" : ""}`} aria-label="Run progress">
        {steps.map((step, i) => {
          const isDone = done.has(step);
          const isCurrent = !finished && !isDone && i === nextIndex;
          const last = compact || i === steps.length - 1;
          return (
            <li key={step} className={`relative flex gap-3 ${compact ? "pb-3" : "pb-4 last:pb-0"}`} aria-current={isCurrent ? "step" : undefined}>
              {/* The line joining this step to the next one. */}
              {!last && (
                <span aria-hidden="true"
                  className={`absolute top-6 bottom-0 left-3 w-px -translate-x-1/2 ${isDone ? "bg-primary-line" : "bg-line"}`} />
              )}
              <span
                aria-hidden="true"
                className={`num relative grid h-6 w-6 shrink-0 place-items-center rounded-full text-2xs font-semibold ${
                  isDone
                    ? "bg-primary text-on-primary"
                    : isCurrent
                      ? "bg-primary-soft text-primary-ink ring-2 ring-primary"
                      : "border border-line-strong bg-inset text-muted"
                }`}
              >
                {isDone ? <Check size={13} strokeWidth={3} /> : isCurrent ? <Spinner size={12} /> : i + 1}
              </span>
              <span className={`pt-0.5 leading-snug ${isDone ? "text-ink-2" : isCurrent ? "font-semibold text-ink" : "text-muted"}`}>
                {LABELS[step] ?? step}
                {counts[step] > 1 && <span className="num text-xs text-muted"> ×{counts[step]}</span>}
                <span className="sr-only">{isDone ? " — done" : isCurrent ? " — in progress" : ""}</span>
              </span>
            </li>
          );
        })}
      </ol>
    </div>
  );
}

/** The same stepper before anything has run: every step pending. */
export function WorkflowPreview({ module }: { module: RunStatus["module"] }) {
  return <RunProgress run={{ module, events: [], status: "completed" }} />;
}
