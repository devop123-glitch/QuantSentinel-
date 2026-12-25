// All charts share one system: two series colours in a fixed order (cyan, then violet), thin
// 1.5px lines, a gradient fill under the main series that fades to transparent, a hairline
// grid, one y-axis, a dashed crosshair with a tooltip, a legend whenever there are two or more
// series, an ARIA label, and a "view data as a table" twin so no value is readable only through
// colour or hover. Decision colours (emerald, rose, amber) are never used for series (D-065).

import {
  Area, Bar, BarChart, CartesianGrid, ComposedChart, Legend, Line, LineChart, ReferenceArea, ReferenceDot,
  ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";

import { CircleCheck, CircleX, TriangleAlert } from "lucide-react";
import { useId } from "react";

import { fmtP } from "../api";
import { DataTable, Tag } from "./ui";

const S1 = "var(--color-series-1)";
const S2 = "var(--color-series-2)";
const GRID = "var(--color-chart-grid)";
const AXIS = "var(--color-line-strong)";
const NEUTRAL = "var(--color-chart-neutral)";
const MUTED = "var(--color-muted)";
const LINE_W = 1.5;

const axisProps = {
  tick: { fill: MUTED, fontSize: 11, fontFamily: "var(--font-mono)" },
  tickLine: false,
  axisLine: { stroke: AXIS },
} as const;

const tooltipProps = {
  contentStyle: {
    background: "var(--color-elevated)",
    border: "1px solid var(--color-line-strong)",
    borderRadius: 8,
    boxShadow: "var(--shadow-pop)",
    padding: "8px 10px",
    fontSize: 12,
    fontFamily: "var(--font-mono)",
    color: "var(--color-ink)",
  },
  labelStyle: { color: "var(--color-muted)", marginBottom: 2 },
  itemStyle: { color: "var(--color-ink)", padding: 0 },
  // A vertical crosshair that follows the pointer.
  cursor: { stroke: "var(--color-faint)", strokeWidth: 1, strokeDasharray: "3 3" },
} as const;

/** A gradient id that is safe inside url(#…) (React ids can contain characters it rejects). */
function useGradientId(prefix: string): string {
  return `${prefix}${useId().replace(/[^a-zA-Z0-9_-]/g, "")}`;
}

/** Vertical fade from the series colour to transparent, for the area under a line. */
function Fade({ id, color, top = 0.26 }: { id: string; color: string; top?: number }) {
  return (
    <defs>
      <linearGradient id={id} x1="0" x2="0" y1="0" y2="1">
        <stop offset="0%" stopColor={color} stopOpacity={top} />
        <stop offset="100%" stopColor={color} stopOpacity={0} />
      </linearGradient>
    </defs>
  );
}

const legendProps = {
  wrapperStyle: { fontSize: 12 },
  iconType: "plainline" as const,
  // Legend text stays in a text colour; the line beside it carries the series colour.
  formatter: (value: string) => <span style={{ color: "var(--color-ink-2)" }}>{value}</span>,
};

const yearTick = (d: string) => d.slice(0, 4);

/** One tick per calendar year (the first plotted date of each year), so no label repeats. */
function yearTicks(dates: string[]): string[] {
  const seen = new Set<string>();
  const ticks: string[] = [];
  for (const d of dates) {
    const y = d.slice(0, 4);
    if (!seen.has(y)) {
      seen.add(y);
      ticks.push(d);
    }
  }
  // The first year is usually a partial one whose tick would sit on the y-axis: drop it.
  return ticks.length > 2 ? ticks.slice(1) : ticks;
}

function Frame({ children, height = 280, label }: { children: React.ReactElement; height?: number; label: string }) {
  return (
    <div role="img" aria-label={label} style={{ width: "100%", height }}>
      <ResponsiveContainer>{children}</ResponsiveContainer>
    </div>
  );
}

/** Growth of 1 for one or two return series, with the out-of-sample period shaded. */
export function CumulativeChart({
  dates, series, oosStart, caption,
}: {
  dates: string[];
  series: { name: string; values: (number | null)[] }[];
  oosStart?: string | null;
  caption: string;
}) {
  const data = dates.map((d, i) => {
    const row: Record<string, string | number | null> = { date: d };
    series.forEach((s) => (row[s.name] = s.values[i] ?? null));
    return row;
  });
  const colors = [S1, S2];
  const fade = useGradientId("cum");
  const shadeFrom = oosStart ? dates.find((d) => d >= oosStart) : undefined;
  return (
    <>
      <Frame label={caption}>
        <ComposedChart data={data} margin={{ top: 8, right: 12, bottom: 0, left: 0 }}>
          <Fade id={fade} color={S1} />
          <CartesianGrid stroke={GRID} vertical={false} />
          <XAxis dataKey="date" {...axisProps} tickFormatter={yearTick} ticks={yearTicks(dates)} />
          <YAxis {...axisProps} axisLine={false} width={44} domain={["auto", "auto"]}
            tickFormatter={(v: number) => v.toFixed(2)} />
          {shadeFrom && (
            <ReferenceArea x1={shadeFrom} x2={dates[dates.length - 1]} fill={NEUTRAL} fillOpacity={0.08}
              label={{ value: "out-of-sample", position: "insideBottomRight", fill: "var(--color-muted)", fontSize: 11 }} />
          )}
          <ReferenceLine y={1} stroke={AXIS} strokeDasharray="2 3" />
          <Tooltip {...tooltipProps} formatter={(v) => (typeof v === "number" ? v.toFixed(3) : "–")} />
          {series.length > 1 && <Legend {...legendProps} />}
          {/* The first series is the one the page is about: it gets the fill. */}
          {series.map((s, i) =>
            i === 0 ? (
              <Area key={s.name} type="monotone" dataKey={s.name} stroke={colors[i]} strokeWidth={LINE_W}
                fill={`url(#${fade})`} dot={false} activeDot={{ r: 3, strokeWidth: 0 }} isAnimationActive={false}
                connectNulls />
            ) : (
              <Line key={s.name} type="monotone" dataKey={s.name} stroke={colors[i]} strokeWidth={LINE_W}
                dot={false} activeDot={{ r: 3, strokeWidth: 0 }} isAnimationActive={false} connectNulls />
            ),
          )}
        </ComposedChart>
      </Frame>
      <DataTable caption={caption} columns={["date", ...series.map((s) => s.name)]}
        rows={data.filter((_, i) => i % Math.ceil(data.length / 60) === 0)
          .map((r) => [r.date, ...series.map((s) => (typeof r[s.name] === "number" ? (r[s.name] as number).toFixed(3) : null))])} />
    </>
  );
}

/** Price history with a marker on each earnings announcement. */
export function PriceChart({
  prices, earnings,
}: {
  prices: { date: string; close: number }[];
  earnings: { date: string; surprise_pct: number | null }[];
}) {
  const byDate = new Map(prices.map((p) => [p.date, p.close]));
  // Snap each earnings date to the nearest plotted date on or after it.
  const marks = earnings
    .map((e) => {
      const p = prices.find((x) => x.date >= e.date);
      return p ? { ...e, date: p.date, close: byDate.get(p.date)! } : null;
    })
    .filter((m): m is { date: string; close: number; surprise_pct: number | null } => m !== null);
  const fade = useGradientId("px");
  return (
    <>
      <Frame height={320} label={`Adjusted closing price with ${marks.length} earnings announcements marked`}>
        <ComposedChart data={prices} margin={{ top: 8, right: 12, bottom: 0, left: 0 }}>
          <Fade id={fade} color={S1} />
          <CartesianGrid stroke={GRID} vertical={false} />
          <XAxis dataKey="date" {...axisProps} tickFormatter={yearTick}
            ticks={yearTicks(prices.map((p) => p.date))} />
          <YAxis {...axisProps} axisLine={false} width={56} domain={["auto", "auto"]} />
          <Tooltip {...tooltipProps} formatter={(v) => (typeof v === "number" ? v.toFixed(2) : "–")} />
          <Area type="monotone" dataKey="close" name="Adjusted close" stroke={S1} strokeWidth={LINE_W}
            fill={`url(#${fade})`} dot={false} activeDot={{ r: 3, strokeWidth: 0 }} isAnimationActive={false} />
          {marks.map((m) => (
            <ReferenceDot key={m.date} x={m.date} y={m.close} r={3.5} fill={S2}
              stroke="var(--color-surface)" strokeWidth={1.5} />
          ))}
        </ComposedChart>
      </Frame>
      <p className="m-0 mt-1 text-xs text-ink-2">
        <span aria-hidden="true" className="mr-1 inline-block h-2 w-2 rounded-full bg-series-2 align-middle" />
        Earnings announcements ({marks.length}), placed on the first session that could react.
      </p>
      <DataTable caption="Earnings announcements" columns={["first reaction date", "EPS surprise (%)"]}
        rows={earnings.map((e) => [e.date, e.surprise_pct === null ? null : e.surprise_pct.toFixed(2)])} />
    </>
  );
}

/** Cumulative average abnormal return around the events. */
export function CarChart({ path }: { path: { rel_day: number; mean_ar: number; caar: number }[] }) {
  return (
    <>
      <Frame height={240} label="Cumulative average abnormal return by session around the events">
        <LineChart data={path} margin={{ top: 8, right: 12, bottom: 16, left: 0 }}>
          <CartesianGrid stroke={GRID} vertical={false} />
          <XAxis dataKey="rel_day" {...axisProps}
            label={{ value: "sessions from the event", position: "insideBottom", offset: -8, fill: MUTED, fontSize: 11 }} />
          <YAxis {...axisProps} axisLine={false} width={52}
            tickFormatter={(v: number) => `${(v * 100).toFixed(1)}%`} />
          <ReferenceLine y={0} stroke={AXIS} />
          <ReferenceLine x={0} stroke="var(--color-faint)" strokeDasharray="2 3"
            label={{ value: "event", position: "insideTopLeft", fill: MUTED, fontSize: 11 }} />
          <Tooltip {...tooltipProps} formatter={(v) => (typeof v === "number" ? `${(v * 100).toFixed(2)}%` : "–")}
            labelFormatter={(d) => `day ${d}`} />
          <Line type="linear" dataKey="caar" name="Cumulative abnormal return" stroke={S1}
            strokeWidth={LINE_W} dot={{ r: 3, strokeWidth: 0, fill: S1 }} activeDot={{ r: 4, strokeWidth: 0 }}
            isAnimationActive={false} />
        </LineChart>
      </Frame>
      <DataTable caption="Cumulative average abnormal return by day"
        columns={["day", "mean abnormal return", "cumulative"]}
        rows={path.map((p) => [p.rel_day, `${(p.mean_ar * 100).toFixed(2)}%`, `${(p.caar * 100).toFixed(2)}%`])} />
    </>
  );
}

/** Where the real reaction sits among reactions on randomly chosen dates. */
export function PlaceboChart({
  histogram, actual,
}: {
  histogram: { x: number[]; count: number[] };
  actual: number;
}) {
  const data = histogram.x.map((x, i) => ({ x, count: histogram.count[i] }));
  // Recharts needs the marker on an existing category: use the bin nearest the actual value.
  const nearest = data.reduce((best, d) => (Math.abs(d.x - actual) < Math.abs(best.x - actual) ? d : best), data[0]);
  const outside = actual < data[0].x || actual > data[data.length - 1].x;
  return (
    <>
      <Frame height={220}
        label={`Distribution of the mean abnormal return on random dates; the actual reaction is ${(actual * 100).toFixed(2)}%`}>
        <BarChart data={data} margin={{ top: 16, right: 12, bottom: 16, left: 0 }} barCategoryGap={2}>
          <CartesianGrid stroke={GRID} vertical={false} />
          <XAxis dataKey="x" {...axisProps} tickFormatter={(v: number) => `${(v * 100).toFixed(1)}%`}
            minTickGap={40}
            label={{ value: "mean abnormal return on random dates", position: "insideBottom", offset: -8, fill: MUTED, fontSize: 11 }} />
          <YAxis {...axisProps} axisLine={false} width={36} />
          <Tooltip {...tooltipProps} cursor={{ fill: "var(--color-line)", fillOpacity: 0.4 }}
            labelFormatter={(v) => `${(Number(v) * 100).toFixed(2)}%`} />
          <Bar dataKey="count" name="Random-date draws" fill={NEUTRAL} fillOpacity={0.35} radius={[2, 2, 0, 0]}
            isAnimationActive={false} />
          <ReferenceLine x={nearest.x} stroke={S1} strokeWidth={2} />
        </BarChart>
      </Frame>
      <p className="m-0 mt-1 text-xs text-ink-2">
        <span aria-hidden="true" className="mr-1.5 inline-block h-3 w-0.5 bg-series-1 align-middle" />
        Actual reaction: {(actual * 100).toFixed(2)}%
        {outside ? " — beyond every one of the random-date draws." : "."}
      </p>
      <DataTable caption="Placebo distribution" columns={["mean abnormal return", "draws"]}
        rows={data.map((d) => [`${(d.x * 100).toFixed(2)}%`, d.count])} />
    </>
  );
}

/** Rolling market beta against the benchmark level the claim refers to. */
export function RollingBetaChart({ path, nullValue }: { path: { date: string; beta: number }[]; nullValue: number }) {
  return (
    <>
      <Frame height={240} label="Rolling market beta over time against the claimed benchmark">
        <LineChart data={path} margin={{ top: 8, right: 12, bottom: 0, left: 0 }}>
          <CartesianGrid stroke={GRID} vertical={false} />
          <XAxis dataKey="date" {...axisProps} tickFormatter={yearTick}
            ticks={yearTicks(path.map((p) => p.date))} />
          <YAxis {...axisProps} axisLine={false} width={40} domain={["auto", "auto"]}
            tickFormatter={(v: number) => v.toFixed(1)} />
          <ReferenceLine y={nullValue} stroke={S2} strokeWidth={LINE_W} strokeDasharray="5 4"
            label={{ value: `claimed benchmark: ${nullValue}`, position: "insideTopRight", fill: "var(--color-ink-2)", fontSize: 11 }} />
          <Tooltip {...tooltipProps} formatter={(v) => (typeof v === "number" ? v.toFixed(3) : "–")} />
          <Line type="monotone" dataKey="beta" name="Rolling beta" stroke={S1} strokeWidth={LINE_W}
            dot={false} activeDot={{ r: 3, strokeWidth: 0 }} isAnimationActive={false} />
        </LineChart>
      </Frame>
      <DataTable caption="Rolling beta" columns={["date", "beta"]}
        rows={path.filter((_, i) => i % Math.ceil(path.length / 40) === 0).map((p) => [p.date, p.beta.toFixed(3)])} />
    </>
  );
}

/** Two bars comparing a canary's "before" and "after" numbers (same unit, one axis). */
export function PairBars({
  items, unit, digits = 2,
}: {
  items: { label: string; value: number }[];
  unit: string;
  digits?: number;
}) {
  return (
    <Frame height={96} label={items.map((i) => `${i.label}: ${i.value.toFixed(digits)} ${unit}`).join("; ")}>
      <BarChart data={items} layout="vertical" margin={{ top: 0, right: 44, bottom: 0, left: 0 }} barCategoryGap={6}>
        <XAxis type="number" hide domain={[(min: number) => Math.min(0, min), (max: number) => Math.max(0, max)]} />
        <YAxis type="category" dataKey="label" {...axisProps} axisLine={false} width={150} />
        <ReferenceLine x={0} stroke={AXIS} />
        <Tooltip {...tooltipProps} cursor={{ fill: "var(--color-line)", fillOpacity: 0.4 }}
          formatter={(v) => (typeof v === "number" ? `${v.toFixed(digits)} ${unit}` : "–")} />
        <Bar dataKey="value" name={unit} fill={S1} fillOpacity={0.85} radius={[0, 3, 3, 0]} isAnimationActive={false}
          label={{ position: "right", fill: "var(--color-ink-2)", fontSize: 11, formatter: (v: unknown) => (typeof v === "number" ? v.toFixed(digits) : "") }} />
      </BarChart>
    </Frame>
  );
}

/** Trust score as a semicircular meter with the number in the middle. */
export function TrustGauge({ score }: { score: number }) {
  const clamped = Math.max(0, Math.min(100, score));
  const r = 70;
  const circumference = Math.PI * r;
  const band = clamped >= 75 ? "good" : clamped >= 45 ? "warn" : "critical";
  const label = clamped >= 75 ? "High trust" : clamped >= 45 ? "Use with caution" : "Low trust";
  const Icon = clamped >= 75 ? CircleCheck : clamped >= 45 ? TriangleAlert : CircleX;
  const pill = {
    good: "border-good-line bg-good-bg text-good-ink",
    warn: "border-warn-line bg-warn-bg text-warn-ink",
    critical: "border-critical-line bg-critical-bg text-critical-ink",
  }[band];
  return (
    <div className="flex flex-col items-center rounded-lg border border-line bg-elevated px-4 pt-4 pb-5" role="img"
      aria-label={`Trust score ${clamped.toFixed(0)} out of 100: ${label}`}>
      <div className="eyebrow">Trust score</div>
      <svg viewBox="0 0 180 104" width="200" aria-hidden="true" className="mt-2">
        {/* Quiet tick marks every 10 points, so the arc reads as a scale. */}
        {Array.from({ length: 11 }, (_, i) => {
          const a = Math.PI * (1 - i / 10);
          return (
            <line key={i} x1={90 + Math.cos(a) * 80} y1={94 - Math.sin(a) * 80} x2={90 + Math.cos(a) * 84}
              y2={94 - Math.sin(a) * 84} stroke="var(--color-faint)" strokeWidth="1" />
          );
        })}
        <path d="M 20 94 A 70 70 0 0 1 160 94" fill="none" stroke="var(--color-line)" strokeWidth="8" strokeLinecap="round" />
        <path d="M 20 94 A 70 70 0 0 1 160 94" fill="none" stroke={`var(--color-${band})`} strokeWidth="8"
          strokeLinecap="round" strokeDasharray={`${(clamped / 100) * circumference} ${circumference}`} />
        <text x="90" y="82" textAnchor="middle" fontSize="36" fontWeight="600" fontFamily="var(--font-mono)"
          letterSpacing="-1.5" fill="var(--color-ink)">
          {clamped.toFixed(0)}
        </text>
        <text x="90" y="99" textAnchor="middle" fontSize="10" fill="var(--color-muted)">out of 100</text>
      </svg>
      <div className={`mt-3 inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-semibold ${pill}`}>
        <Icon size={14} aria-hidden="true" />
        {label}
      </div>
    </div>
  );
}

// p-values span many orders of magnitude, so the scale is logarithmic from 0.0001 to 1.
const P_FLOOR = 1e-4;
const pos = (p: number) => ((Math.log10(Math.min(1, Math.max(P_FLOOR, p))) + 4) / 4) * 100;

/** Where the p-value sits against the significance level α: the picture behind the verdict's
 *  significance rule. Every number shown comes from the engine; this only places them. */
export function SignificanceScale({
  rawP, adjustedP, alpha,
}: {
  rawP: number | null;
  adjustedP: number;
  alpha: number;
}) {
  const xa = pos(alpha);
  const xAdj = pos(adjustedP);
  const xRaw = rawP === null ? null : pos(rawP);
  const significant = adjustedP < alpha;
  const borderline = Math.abs(adjustedP - alpha) <= 0.01;
  const ticks = [0.0001, 0.001, 0.01, 0.1, 1].filter((t) => Math.abs(pos(t) - xa) > 6);
  // Keep a label inside the track when its marker is near either end.
  const anchor = (x: number) => (x < 18 ? "translate-x-0" : x > 82 ? "-translate-x-full" : "-translate-x-1/2");
  const rawSeparate = xRaw !== null && Math.abs(xRaw - xAdj) >= 1;
  return (
    <div>
      <div role="img"
        aria-label={`FDR-adjusted p-value ${fmtP(adjustedP)} against a significance level of ${alpha}: ${significant ? "significant" : "not significant"}.${rawP === null ? "" : ` Raw p-value ${fmtP(rawP)}.`}`}>
        <div aria-hidden="true" className="relative pt-12 pb-7">
          {/* marker labels */}
          <div className={`absolute top-0 text-xs font-semibold whitespace-nowrap text-ink ${anchor(xAdj)}`}
            style={{ left: `${xAdj}%` }}>
            adjusted p <span className="num">{fmtP(adjustedP)}</span>
          </div>
          {xRaw !== null && (
            <div className={`absolute top-5 text-xs whitespace-nowrap text-muted ${anchor(xRaw)}`}
              style={{ left: `${xRaw}%` }}>
              raw p <span className="num">{fmtP(rawP)}</span>
            </div>
          )}
          {/* track: the significant region, then the rest */}
          <div className="relative h-10 overflow-hidden rounded-lg border border-line">
            <div className="absolute inset-y-0 left-0 bg-chart-region/15" style={{ width: `${xa}%` }} />
            <div className="absolute inset-y-0 right-0 bg-chart-neutral/10" style={{ left: `${xa}%` }} />
            <div className="absolute inset-y-0 w-px bg-ink" style={{ left: `${xa}%` }} />
            <span className="absolute top-1/2 left-3 -translate-y-1/2 text-xs font-medium text-primary-ink">
              significant
            </span>
            <span className="absolute top-1/2 right-3 -translate-y-1/2 text-xs font-medium text-muted">
              not significant
            </span>
          </div>
          {/* markers, drawn over the track */}
          {rawSeparate && (
            <div className="absolute top-10 h-14 border-l-2 border-dashed border-muted" style={{ left: `${xRaw}%` }} />
          )}
          <div className="absolute top-10 h-14 w-[3px] -translate-x-1/2 rounded-full bg-series-1"
            style={{ left: `clamp(2px, ${xAdj}%, calc(100% - 2px))` }} />
          {/* axis */}
          <div className="num absolute bottom-0 -translate-x-1/2 text-xs font-semibold text-ink" style={{ left: `${xa}%` }}>
            α = {alpha}
          </div>
          {ticks.map((t) => (
            <div key={t} className={`num absolute bottom-0 text-xs text-muted ${anchor(pos(t))}`}
              style={{ left: `${pos(t)}%` }}>
              {t}
            </div>
          ))}
        </div>
      </div>
      <div className="mt-3 flex flex-wrap items-center gap-x-4 gap-y-2 text-xs text-muted">
        <span className="flex items-center gap-1.5">
          <span aria-hidden="true" className="inline-block h-3 w-0.5 rounded-full bg-series-1" />
          FDR-adjusted p (the one that decides)
        </span>
        {rawP !== null && (
          <span className="flex items-center gap-1.5">
            <span aria-hidden="true" className="inline-block h-3 border-l-2 border-dashed border-muted" />
            raw p
          </span>
        )}
        <span>logarithmic p-value axis</span>
        {borderline && <Tag tone="warn" icon={TriangleAlert}>Borderline: within 0.01 of α</Tag>}
      </div>
    </div>
  );
}
