// Shared building blocks. Pages compose these and never style a card, button, table or badge
// by hand, so the whole app changes in one place. Colours come from tokens.css only.

import {
  ArrowDown, ArrowUp, ArrowUpDown, Check, ChevronDown, ChevronUp, CircleAlert, CircleCheck, CircleHelp, CircleX,
  Diamond, type LucideIcon, LoaderCircle, Minus, Octagon, Circle, Triangle, TriangleAlert, X,
} from "lucide-react";
import { type ReactNode, useId, useMemo, useState } from "react";

import type { Reason, Verdict } from "../api";

type Tone = "good" | "critical" | "warn";

const TONE: Record<Tone, { box: string; text: string; icon: string; bar: string }> = {
  good: { box: "border-good-line bg-good-bg", text: "text-good-ink", icon: "text-good", bar: "bg-good" },
  critical: { box: "border-critical-line bg-critical-bg", text: "text-critical-ink", icon: "text-critical", bar: "bg-critical" },
  warn: { box: "border-warn-line bg-warn-bg", text: "text-warn-ink", icon: "text-warn", bar: "bg-warn" },
};

export function Spinner({ size = 16 }: { size?: number }) {
  return <LoaderCircle size={size} aria-hidden="true" className="shrink-0 animate-spin" />;
}

/** "H" with a true subscript, so the symbol looks the same in every font (not every font
 *  file carries the Unicode subscript digits). `n` is 0 for the null, 1 for the alternative. */
export function H({ n = 0 }: { n?: 0 | 1 }) {
  return (
    <span className="whitespace-nowrap">
      H<sub className="text-[0.7em]">{n}</sub>
    </span>
  );
}

// ---------------------------------------------------------------- layout

export function PageHeader({
  eyebrow, title, children, aside,
}: {
  eyebrow: string;
  title: string;
  children?: ReactNode;
  aside?: ReactNode;
}) {
  return (
    <header className="flex flex-wrap items-end justify-between gap-x-8 gap-y-4 border-b border-line pb-6">
      <div className="min-w-0">
        <p className="eyebrow m-0 text-primary-ink">{eyebrow}</p>
        <h1 className="m-0 mt-2 text-2xl font-semibold text-ink sm:text-3xl">{title}</h1>
        {children && <p className="m-0 mt-2 max-w-3xl text-sm leading-relaxed text-muted">{children}</p>}
      </div>
      {aside}
    </header>
  );
}

/** Desktop: inputs on the left (sticky), results on the right. Mobile: stacked. */
export function TwoColumn({ left, right, wideLeft }: { left: ReactNode; right: ReactNode; wideLeft?: boolean }) {
  return (
    <div className={`grid items-start gap-6 ${wideLeft ? "xl:grid-cols-2" : "lg:grid-cols-[minmax(0,24rem)_minmax(0,1fr)] 2xl:grid-cols-[minmax(0,26rem)_minmax(0,1fr)]"}`}>
      {/* A sticky column taller than the window would hide its own bottom, so it scrolls.
          top-18 = the 56px top bar plus 16px. */}
      <div className={`-m-1 min-w-0 space-y-6 p-1 ${
        wideLeft
          ? "xl:sticky xl:top-18 xl:max-h-[calc(100vh-5.5rem)] xl:overflow-y-auto"
          : "lg:sticky lg:top-18 lg:max-h-[calc(100vh-5.5rem)] lg:overflow-y-auto"
      }`}>
        {left}
      </div>
      <div className="stagger min-w-0 space-y-6" aria-live="polite">{right}</div>
    </div>
  );
}

export function Card({
  title, subtitle, children, aside, className, icon: IconC,
}: {
  title?: string;
  subtitle?: ReactNode;
  children: ReactNode;
  aside?: ReactNode;
  className?: string;
  icon?: LucideIcon;
}) {
  return (
    <section className={`card animate-rise p-5 sm:p-6 ${className ?? ""}`}>
      {(title || aside) && (
        <div className="mb-5 flex flex-wrap items-start justify-between gap-x-4 gap-y-2">
          <div className="flex min-w-0 items-start gap-3">
            {IconC && (
              <span className="mt-0.5 grid h-7 w-7 shrink-0 place-items-center rounded-md border border-line bg-elevated text-muted">
                <IconC size={15} aria-hidden="true" />
              </span>
            )}
            <div className="min-w-0">
              {title && <h2 className="m-0 text-sm font-semibold tracking-normal text-ink">{title}</h2>}
              {subtitle && <p className="m-0 mt-1 text-13 leading-relaxed text-muted">{subtitle}</p>}
            </div>
          </div>
          {aside}
        </div>
      )}
      {children}
    </section>
  );
}

/** A small heading inside a card. */
export function SectionTitle({ children }: { children: ReactNode }) {
  return <h3 className="eyebrow m-0 mt-7 mb-3">{children}</h3>;
}

export function Disclaimer() {
  return (
    <p className="m-0 text-xs leading-relaxed text-muted">
      <strong className="font-semibold text-ink-2">Not investment advice.</strong> H₀ reports whether a claim is
      statistically supported by historical data. It does not recommend buying, selling or holding any
      security, and past results do not predict future returns.
    </p>
  );
}

// ---------------------------------------------------------------- decisions

// Decision colours are reserved for verdicts and severities, and always come with an icon and
// a word, so the meaning never depends on colour alone.
const VERDICT: Record<string, { Icon: LucideIcon; label: string; tone: Tone; gloss: string }> = {
  supported: {
    Icon: CircleCheck, label: "Supported", tone: "good",
    gloss: "Every verdict rule passed on this data.",
  },
  rejected: {
    Icon: CircleX, label: "Rejected", tone: "critical",
    gloss: "This test on this data does not support the claim. It does not prove the claim false.",
  },
  inconclusive: {
    Icon: CircleHelp, label: "Inconclusive", tone: "warn",
    gloss: "There is not enough data to decide either way.",
  },
};

export function VerdictBadge({ verdict }: { verdict: Verdict | string | null | undefined }) {
  const v = verdict ? VERDICT[verdict] : undefined;
  if (!v) return <span className="text-13 text-muted">Not tested</span>;
  const t = TONE[v.tone];
  return (
    <span className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-semibold whitespace-nowrap ${t.box} ${t.text}`}>
      <v.Icon size={13} aria-hidden="true" className={t.icon} />
      {v.label}
    </span>
  );
}

/** The decision on the null hypothesis as the engine recorded it (the "significance" rule). */
export function nullDecision(reasons: Reason[]): { rejected: boolean; detail: string } | null {
  const r = reasons.find((x) => x.code.endsWith("_significance"));
  return r ? { rejected: r.passed, detail: r.detail } : null;
}

/** The hero of a result: the verdict in words, with its colour, icon and what it means. */
export function DecisionBanner({ verdict, claim, reasons }: { verdict: string; claim: string; reasons: Reason[] }) {
  const v = VERDICT[verdict];
  if (!v) return null;
  const t = TONE[v.tone];
  const h0 = nullDecision(reasons);
  return (
    <section className={`relative animate-rise overflow-hidden rounded-card border p-6 pl-7 ${t.box}`}
      aria-label={`Verdict: ${v.label}`}>
      <span aria-hidden="true" className={`absolute inset-y-0 left-0 w-1 ${t.bar}`} />
      <div className="flex items-start gap-4">
        <v.Icon size={36} strokeWidth={1.75} aria-hidden="true" className={`mt-1 shrink-0 ${t.icon}`} />
        <div className="min-w-0">
          <p className={`eyebrow m-0 ${t.text}`}>Verdict</p>
          <h2 className={`m-0 mt-1 text-3xl font-semibold ${t.text}`}>{v.label}</h2>
          <p className="m-0 mt-3 text-base leading-snug font-medium text-ink">“{claim}”</p>
          <p className="m-0 mt-2 text-sm leading-relaxed text-ink-2">{v.gloss}</p>
          {h0 && (
            <p className="m-0 mt-4 flex flex-wrap items-center gap-x-3 gap-y-1 border-t border-current/15 pt-3 text-sm text-ink-2">
              <span className="font-semibold text-ink">
                {h0.rejected ? <><H /> rejected</> : <>Failed to reject <H /></>}
              </span>
              <span className="num text-xs">{h0.detail}</span>
            </p>
          )}
        </div>
      </div>
    </section>
  );
}

// One shape per severity (not only one colour): octagon, triangle, diamond, dot.
const SEVERITY: Record<string, { Icon: LucideIcon; cls: string; bar: string }> = {
  critical: { Icon: Octagon, cls: "border-critical-line bg-critical-bg text-critical-ink", bar: "bg-critical" },
  high: { Icon: Triangle, cls: "border-warn-line bg-warn-bg text-serious", bar: "bg-serious" },
  medium: { Icon: Diamond, cls: "border-warn-line bg-warn-bg text-warn-ink", bar: "bg-warn" },
  low: { Icon: Circle, cls: "border-line bg-inset text-muted", bar: "bg-line-strong" },
  info: { Icon: Circle, cls: "border-line bg-inset text-muted", bar: "bg-line-strong" },
};

/** Colour class for the bar on the left edge of a finding, matching its severity tag. */
export function severityBar(severity: string): string {
  return (SEVERITY[severity] ?? SEVERITY.info).bar;
}

export function SeverityTag({ severity }: { severity: string }) {
  const s = SEVERITY[severity] ?? SEVERITY.info;
  return (
    <span className={`inline-flex items-center gap-1 rounded-md border px-1.5 py-0.5 text-2xs font-semibold tracking-wide uppercase ${s.cls}`}>
      <s.Icon size={10} fill="currentColor" aria-hidden="true" />
      {severity}
    </span>
  );
}

export function Tag({
  children, tone = "neutral", icon: IconC,
}: {
  children: ReactNode;
  tone?: "neutral" | "good" | "warn" | "primary" | "accent";
  icon?: LucideIcon;
}) {
  const cls = {
    good: "border-good-line bg-good-bg text-good-ink",
    warn: "border-warn-line bg-warn-bg text-warn-ink",
    primary: "border-primary-line bg-primary-soft text-primary-ink",
    accent: "border-accent-line bg-accent-soft text-accent-ink",
    neutral: "border-line bg-elevated text-ink-2",
  }[tone];
  return (
    <span className={`inline-flex items-center gap-1 rounded-md border px-1.5 py-0.5 text-xs font-medium ${cls}`}>
      {IconC && <IconC size={12} aria-hidden="true" />}
      {children}
    </span>
  );
}

const RUN_STATUS: Record<string, { label: string; cls: string; icon: ReactNode }> = {
  running: { label: "Running", cls: "border-primary-line bg-primary-soft text-primary-ink", icon: <Spinner size={12} /> },
  completed: { label: "Completed", cls: "border-line bg-elevated text-ink-2", icon: <Check size={12} aria-hidden="true" /> },
  failed: { label: "Failed", cls: "border-critical-line bg-critical-bg text-critical-ink", icon: <X size={12} aria-hidden="true" /> },
  awaiting_clarification: {
    label: "Needs your answer",
    cls: "border-warn-line bg-warn-bg text-warn-ink",
    icon: <CircleHelp size={12} aria-hidden="true" />,
  },
};

/** The state of a run, as a pill with an icon and a word. */
export function StatusPill({ status }: { status: string }) {
  const s = RUN_STATUS[status] ?? { label: status.replaceAll("_", " "), cls: "border-line bg-elevated text-ink-2", icon: null };
  return (
    <span className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-semibold ${s.cls}`}>
      {s.icon}
      {s.label}
    </span>
  );
}

// ---------------------------------------------------------------- numbers

/** A tiny trend line for a KPI tile. It draws an engine series that is also charted (with a
 *  table view) elsewhere on the page, so it is decoration and hidden from screen readers. */
export function Sparkline({ values, className }: { values: (number | null | undefined)[]; className?: string }) {
  const id = `spark${useId().replace(/[^a-zA-Z0-9_-]/g, "")}`;
  const pts = useMemo(() => {
    const v = values.filter((x): x is number => typeof x === "number" && Number.isFinite(x));
    if (v.length < 2) return null;
    // At most ~80 points: a 96px line cannot show more.
    const step = Math.max(1, Math.floor(v.length / 80));
    const s = v.filter((_, i) => i % step === 0 || i === v.length - 1);
    const lo = Math.min(...s);
    const hi = Math.max(...s);
    const span = hi - lo || 1;
    return s.map((y, i) => [(i / (s.length - 1)) * 100, 28 - ((y - lo) / span) * 24] as const);
  }, [values]);
  if (!pts) return null;
  const line = `M${pts.map(([x, y]) => `${x.toFixed(2)},${y.toFixed(2)}`).join(" L")}`;
  return (
    <svg viewBox="0 0 100 30" preserveAspectRatio="none" aria-hidden="true" className={`h-8 w-24 ${className ?? ""}`}>
      <defs>
        <linearGradient id={id} x1="0" x2="0" y1="0" y2="1">
          <stop offset="0%" stopColor="var(--color-series-1)" stopOpacity="0.28" />
          <stop offset="100%" stopColor="var(--color-series-1)" stopOpacity="0" />
        </linearGradient>
      </defs>
      <path d={`${line} L100,30 L0,30 Z`} fill={`url(#${id})`} />
      <path d={line} fill="none" stroke="var(--color-series-1)" strokeWidth="1.5" vectorEffect="non-scaling-stroke"
        strokeLinejoin="round" />
    </svg>
  );
}

export interface DeltaInfo {
  /** Which way the number moved. */
  dir: "up" | "down" | "flat";
  /** What the move means: good, bad, or neither. Decides the colour, never the arrow. */
  tone?: "good" | "critical" | "neutral";
  /** Words for the comparison, built only from numbers the engine returned (nothing is
   *  subtracted here: a difference the engine did not compute is not shown). */
  text: string;
}

/** A ▲/▼ chip under a KPI. Arrow + words + colour, so colour is never the only signal. */
export function Delta({ dir, tone = "neutral", text }: DeltaInfo) {
  const Icon = dir === "up" ? ArrowUp : dir === "down" ? ArrowDown : Minus;
  const cls = {
    good: "border-good-line bg-good-bg text-good-ink",
    critical: "border-critical-line bg-critical-bg text-critical-ink",
    neutral: "border-line bg-inset text-muted",
  }[tone];
  return (
    <span className={`inline-flex max-w-full items-center gap-1 rounded-md border px-1.5 py-0.5 text-2xs font-medium ${cls}`}>
      <Icon size={11} strokeWidth={2.5} aria-hidden="true" className="shrink-0" />
      <span className="sr-only">{dir === "flat" ? "unchanged" : dir === "up" ? "higher" : "lower"}, </span>
      <span className="truncate">{text}</span>
    </span>
  );
}

/** One headline number: label, big monospace value, optional delta chip and sparkline.
 *  Values appear as they are; they do not "count up", because an animated statistic shows
 *  numbers the engine never produced (a p-value sweeping past 0.05 on its way to 0.3). */
export function Stat({
  label, value, hint, delta, spark, size = "md",
}: {
  label: string;
  value: ReactNode;
  hint?: ReactNode;
  delta?: DeltaInfo;
  spark?: (number | null | undefined)[];
  size?: "md" | "lg";
}) {
  return (
    <div className="relative min-w-0 overflow-hidden rounded-lg border border-line bg-elevated px-4 py-3">
      <div className="text-2xs font-semibold tracking-[0.06em] text-muted uppercase">{label}</div>
      <div className="mt-1.5 flex items-end justify-between gap-3">
        <div className={`num leading-none font-semibold text-ink ${size === "lg" ? "text-3xl" : "text-2xl"}`}>{value}</div>
        {spark && <Sparkline values={spark} className="-mb-1 shrink-0" />}
      </div>
      {delta && <div className="mt-2"><Delta {...delta} /></div>}
      {hint && <div className="mt-1.5 text-xs leading-snug text-muted">{hint}</div>}
    </div>
  );
}

// ---------------------------------------------------------------- controls

export function Button({
  children, onClick, disabled, kind = "primary", type = "button", icon, label, progress, size = "md",
}: {
  children?: ReactNode;
  onClick?: () => void;
  disabled?: boolean;
  kind?: "primary" | "secondary" | "ghost";
  type?: "button" | "submit";
  icon?: ReactNode;
  /** Accessible name for an icon-only button. */
  label?: string;
  /** 0–1: a thin progress bar along the bottom edge (a run in progress). */
  progress?: number;
  size?: "sm" | "md";
}) {
  const cls = {
    primary: "bg-primary text-on-primary hover:bg-primary-hover hover:shadow-glow",
    secondary: "border border-line-strong bg-elevated text-ink hover:border-faint hover:bg-inset",
    ghost: "text-muted hover:bg-elevated hover:text-ink",
  }[kind];
  const h = size === "sm" ? "min-h-8 text-13" : "min-h-10 text-sm pointer-coarse:min-h-11";
  return (
    <button
      type={type}
      onClick={onClick}
      disabled={disabled}
      aria-label={label}
      title={label}
      className={`relative inline-flex cursor-pointer items-center justify-center gap-2 overflow-hidden rounded-lg font-semibold whitespace-nowrap transition-[background-color,border-color,color,box-shadow] duration-150 active:translate-y-px disabled:cursor-not-allowed disabled:opacity-50 disabled:hover:shadow-none ${h} ${
        children ? (size === "sm" ? "px-3" : "px-4") : size === "sm" ? "min-w-8" : "min-w-10 pointer-coarse:min-w-11"
      } ${cls}`}
    >
      {icon}
      {children}
      {progress !== undefined && (
        <span aria-hidden="true" className="absolute inset-x-0 bottom-0 h-0.5 bg-on-primary/15">
          <span className="block h-full bg-on-primary/70 transition-[width] duration-300 ease-out"
            style={{ width: `${Math.round(Math.max(0.04, Math.min(1, progress)) * 100)}%` }} />
        </span>
      )}
    </button>
  );
}

/** A label above a form control. */
export function Field({ label, children, className }: { label: string; children: ReactNode; className?: string }) {
  return (
    <label className={`block text-sm text-ink ${className ?? ""}`}>
      <span className="mb-1.5 block text-xs font-medium text-muted">{label}</span>
      {children}
    </label>
  );
}

/** Two or three exclusive options side by side. Real radio inputs, so arrow keys work. */
export function Segmented<T extends string | number>({
  label, name, value, onChange, options,
}: {
  label: string;
  name: string;
  value: T;
  onChange: (v: T) => void;
  options: { value: T; label: string }[];
}) {
  return (
    <fieldset className="m-0 min-w-0 border-0 p-0">
      <legend className="mb-1.5 p-0 text-xs font-medium text-muted">{label}</legend>
      <div className="flex rounded-lg border border-line bg-inset p-0.5">
        {options.map((o) => (
          <label key={String(o.value)}
            className="flex min-h-8 flex-1 cursor-pointer items-center justify-center rounded-md px-3 text-center text-13 font-medium text-muted transition-colors duration-150 hover:text-ink has-checked:bg-elevated has-checked:text-ink has-checked:shadow-[inset_0_0_0_1px_var(--color-line-strong)] has-focus-visible:outline-2 has-focus-visible:outline-offset-2 has-focus-visible:outline-primary pointer-coarse:min-h-10">
            <input type="radio" name={name} className="sr-only" checked={value === o.value}
              onChange={() => onChange(o.value)} />
            {o.label}
          </label>
        ))}
      </div>
    </fieldset>
  );
}

/** A short list of exclusive choices shown as chips. Also real radio inputs. */
export function Chips<T extends string | number>({
  label, name, value, onChange, options,
}: {
  label: string;
  name: string;
  value: T;
  onChange: (v: T) => void;
  options: { value: T; label: string }[];
}) {
  return (
    <fieldset className="m-0 min-w-0 border-0 p-0">
      <legend className="mb-1.5 p-0 text-xs font-medium text-muted">{label}</legend>
      <div className="flex flex-wrap gap-2">
        {options.map((o) => (
          <label key={String(o.value)}
            className="flex min-h-8 cursor-pointer items-center rounded-full border border-line-strong bg-inset px-3 text-13 font-medium text-ink-2 transition-colors duration-150 hover:border-faint has-checked:border-primary has-checked:bg-primary-soft has-checked:text-primary-ink has-focus-visible:outline-2 has-focus-visible:outline-offset-2 has-focus-visible:outline-primary pointer-coarse:min-h-10">
            <input type="radio" name={name} className="sr-only" checked={value === o.value}
              onChange={() => onChange(o.value)} />
            {o.label}
          </label>
        ))}
      </div>
    </fieldset>
  );
}

// ---------------------------------------------------------------- states

export function ErrorBox({ message }: { message: string }) {
  return (
    <div role="alert" className="flex items-start gap-2.5 rounded-lg border border-critical-line bg-critical-bg px-4 py-3 text-sm text-critical-ink">
      <CircleAlert size={16} aria-hidden="true" className="mt-0.5 shrink-0 text-critical" />
      <span className="min-w-0 leading-relaxed break-words">{message}</span>
    </div>
  );
}

/** What a panel shows before there is anything to show. */
export function EmptyState({ icon: IconC, title, children }: { icon?: LucideIcon; title?: string; children: ReactNode }) {
  return (
    <div className="flex flex-col items-center rounded-card border border-dashed border-line-strong px-6 py-12 text-center">
      {IconC && (
        <span className="mb-4 grid h-11 w-11 place-items-center rounded-lg border border-line bg-elevated text-primary-ink">
          <IconC size={20} aria-hidden="true" />
        </span>
      )}
      {title && <p className="m-0 text-sm font-semibold text-ink">{title}</p>}
      <p className={`m-0 max-w-md text-13 leading-relaxed text-muted ${title ? "mt-1.5" : ""}`}>{children}</p>
    </div>
  );
}

/** Shimmering placeholder blocks in the shape of a result, shown while a run is in progress. */
export function ResultSkeleton({ label }: { label: string }) {
  return (
    <div role="status" aria-label={label} className="space-y-6">
      <div className="card p-6">
        <div className="skeleton h-3 w-20" />
        <div className="skeleton mt-3 h-8 w-56" />
        <div className="skeleton mt-4 h-4 w-full max-w-lg" />
      </div>
      <div className="card p-6">
        <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
          {[0, 1, 2, 3].map((i) => <div key={i} className="skeleton h-20" />)}
        </div>
        <div className="skeleton mt-6 h-56" />
      </div>
    </div>
  );
}

export function SkeletonLines({ rows = 3 }: { rows?: number }) {
  return (
    <div role="status" aria-label="Loading" className="space-y-3">
      {Array.from({ length: rows }, (_, i) => <div key={i} className="skeleton h-10" />)}
    </div>
  );
}

// ---------------------------------------------------------------- content

/** The verdict rules as a checklist: a tick for a rule that passed, a warning for one that did not. */
export function RuleList({ reasons }: { reasons: Reason[] }) {
  return (
    <ul className="m-0 grid list-none gap-x-8 gap-y-3 p-0 text-sm md:grid-cols-2">
      {reasons.map((r) => (
        <li key={r.code} className="flex gap-3 rounded-lg border border-line bg-inset px-3 py-2.5">
          {r.passed
            ? <CircleCheck size={17} role="img" aria-label="passed" className="mt-0.5 shrink-0 text-good" />
            : <TriangleAlert size={17} role="img" aria-label="not passed" className="mt-0.5 shrink-0 text-warn" />}
          <span className="min-w-0">
            <span className="num text-2xs text-muted">{r.code}</span>
            <span className="block text-13 leading-snug text-ink">{r.detail}</span>
          </span>
        </li>
      ))}
    </ul>
  );
}

/** Model-written prose in a soft card, shown only after the grounding check passed. */
export function Prose({ text }: { text: string }) {
  return (
    <div className="space-y-3 rounded-lg border border-line bg-inset px-5 py-4 text-sm leading-relaxed text-ink-2">
      {text.split(/\n\s*\n/).map((p, i) => <p key={i} className="m-0 max-w-prose">{p}</p>)}
    </div>
  );
}

/** A readable pair of hypotheses, e.g. "H₀: μ = 0". */
export function Hypotheses({ h0, h1, note }: { h0: string; h1: string; note?: string }) {
  return (
    <div className="rounded-lg border border-line bg-inset px-4 py-3">
      <dl className="m-0 grid grid-cols-[auto_1fr] gap-x-3 gap-y-1.5 text-sm">
        <dt className="num font-semibold text-primary-ink"><H /></dt>
        <dd className="num m-0 text-ink">{h0}</dd>
        <dt className="num font-semibold text-accent-ink"><H n={1} /></dt>
        <dd className="num m-0 text-ink">{h1}</dd>
      </dl>
      {note && <p className="m-0 mt-2 text-xs leading-relaxed text-muted">{note}</p>}
    </div>
  );
}

/** Accessible "table view" twin for a chart: the same numbers, collapsed by default. */
export function DataTable({ columns, rows, caption }: { columns: string[]; rows: (string | number | null)[][]; caption: string }) {
  return (
    <details className="disclosure mt-3 text-xs text-muted">
      <summary className="font-medium hover:text-ink">View data as a table</summary>
      <div className="tbl-wrap mt-2 max-h-56">
        <table className="tbl">
          <caption className="sr-only">{caption}</caption>
          <thead>
            <tr>
              {columns.map((c, j) => <th key={c} className={j ? "num" : ""}>{c}</th>)}
            </tr>
          </thead>
          <tbody>
            {rows.map((r, i) => (
              <tr key={i}>
                {r.map((v, j) => (
                  <td key={j} className={`py-1.5 text-xs ${j ? "num" : "font-mono whitespace-nowrap"}`}>{v ?? "–"}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </details>
  );
}

// ---------------------------------------------------------------- sortable tables

type SortValue = string | number | null | undefined;
type SortDir = "asc" | "desc";

/** Client-side sorting of rows the API already returned (it reorders, it never computes).
 *  Missing values sort last in both directions. `null` key = the API's own order. */
export function useSort<T>(
  rows: T[],
  getters: Record<string, (row: T) => SortValue>,
  initial: { key: string | null; dir: SortDir } = { key: null, dir: "asc" },
) {
  const [sort, setSort] = useState(initial);
  const sorted = useMemo(() => {
    if (!sort.key || !getters[sort.key]) return rows;
    const get = getters[sort.key];
    const sign = sort.dir === "asc" ? 1 : -1;
    return [...rows].sort((a, b) => {
      const x = get(a);
      const y = get(b);
      const xm = x === null || x === undefined || (typeof x === "number" && Number.isNaN(x));
      const ym = y === null || y === undefined || (typeof y === "number" && Number.isNaN(y));
      if (xm || ym) return xm === ym ? 0 : xm ? 1 : -1;
      if (typeof x === "number" && typeof y === "number") return (x - y) * sign;
      return String(x).localeCompare(String(y), undefined, { numeric: true }) * sign;
    });
  }, [rows, sort, getters]);
  const toggle = (key: string) =>
    setSort((s) => (s.key !== key ? { key, dir: "asc" } : s.dir === "asc" ? { key, dir: "desc" } : { key: null, dir: "asc" }));
  return { rows: sorted, sort, toggle };
}

/** A column header that sorts its table: ascending, descending, then back to the API's order. */
export function SortTh({
  label, sortKey, sort, onSort, num,
}: {
  label: string;
  sortKey: string;
  sort: { key: string | null; dir: SortDir };
  onSort: (key: string) => void;
  num?: boolean;
}) {
  const active = sort.key === sortKey;
  const Icon = !active ? ArrowUpDown : sort.dir === "asc" ? ChevronUp : ChevronDown;
  return (
    <th className={num ? "num" : ""} aria-sort={active ? (sort.dir === "asc" ? "ascending" : "descending") : "none"}>
      <button type="button" onClick={() => onSort(sortKey)}
        className={`inline-flex cursor-pointer items-center gap-1 rounded uppercase transition-colors duration-150 hover:text-ink ${num ? "flex-row-reverse" : ""} ${active ? "text-ink" : ""}`}>
        {label}
        <Icon size={12} aria-hidden="true" className={active ? "text-primary-ink" : "opacity-50"} />
      </button>
    </th>
  );
}
