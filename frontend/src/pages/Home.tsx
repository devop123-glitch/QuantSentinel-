import { ArrowRight, Check } from "lucide-react";
import { useEffect, useState } from "react";
import { Link } from "react-router-dom";

import { api, ApiError, fmtDate, fmtDateTime } from "../api";
import { PAGES } from "../components/CommandPalette";
import { loadFreshness } from "../components/freshness";
import { NullCurve2D, NullTerrain3D, Scene3DCard } from "../components/three";
import { Card, ErrorBox, H, SkeletonLines, Stat, Tag } from "../components/ui";

const MODULES: { to: string; letter: string; name: string; blurb: string; points: string[] }[] = [
  {
    to: "/verify",
    letter: "A",
    name: "Hypothesis Verifier",
    blurb: "Type a claim such as “past winners keep winning”. It becomes a strict test specification, runs through real statistical tests, and comes back Supported, Rejected or Inconclusive.",
    points: ["Newey–West t-test, block bootstrap", "Out-of-sample, cost and regime checks", "False-discovery control across every test ever run"],
  },
  {
    to: "/critic",
    letter: "B",
    name: "Backtest Critic",
    blurb: "Upload strategy code. Static analysis and “canary” tests look for lookahead, survivorship bias, leakage and overfitting, then the strategy is re-scored honestly.",
    points: ["AST rules with line numbers", "Future-scramble, lag, noise and survivorship canaries", "Deflated Sharpe, PBO and a trust score"],
  },
  {
    to: "/lens",
    letter: "C",
    name: "Stock Lens",
    blurb: "Pick one stock. Claims from you, from news headlines and from standard templates are tested with event studies, factor regressions and placebo tests.",
    points: ["Earnings event studies with placebo dates", "Market, sector and factor exposures", "India VIX and USD/INR sensitivity"],
  },
];

// Who does what when a claim is tested. The model appears twice and never produces a number.
const PIPELINE: { step: string; who: "LLM" | "Engine"; text: string }[] = [
  { step: "Formalise", who: "LLM", text: "The claim is translated into a strict test specification." },
  { step: "Audit", who: "Engine", text: "Whitelisted signal, valid dates, enough data, no survivorship." },
  { step: "Test", who: "Engine", text: "Backtest, Newey–West, bootstrap, out-of-sample, costs, regimes." },
  { step: "Verdict", who: "Engine", text: "Fixed rules plus false-discovery correction decide." },
  { step: "Explain", who: "LLM", text: "The result is written up in plain language." },
  { step: "Ground", who: "Engine", text: "Every number in the text must exist in the results." },
];

const icon = (to: string) => PAGES.find((p) => p.to === to)!.icon;

export default function Home() {
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const [fresh, setFresh] = useState<Record<string, any> | null>(null);
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const [meta, setMeta] = useState<Record<string, any> | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    Promise.all([loadFreshness(), api.meta()])
      .then(([f, m]) => {
        setFresh(f);
        setMeta(m);
      })
      .catch((e) => setError(e instanceof ApiError ? e.message : "Could not reach the API."));
  }, []);

  const lastIngest = fresh?.recent_ingestions?.[0];
  return (
    <div className="mx-auto max-w-[1440px] space-y-16">
      {/* ------------------------------------------------ hero */}
      <section className="relative grid items-center gap-10 pt-2 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.05fr)] lg:pt-6 xl:gap-16">
        {/* One soft light behind the hero, the page's only decorative glow. */}
        <div aria-hidden="true"
          className="pointer-events-none absolute -top-24 right-0 -z-10 h-[28rem] w-[min(48rem,100%)] rounded-full bg-[radial-gradient(closest-side,color-mix(in_srgb,var(--color-primary)_10%,transparent),transparent)]" />
        <div className="stagger">
          <p className="m-0 inline-flex items-center gap-2 rounded-full border border-line bg-surface px-3 py-1 text-xs text-muted">
            <span aria-hidden="true" className="h-1.5 w-1.5 rounded-full bg-primary" />
            Research platform · NSE · NIFTY 50
          </p>
          <h1 className="m-0 mt-5 text-3xl font-semibold text-ink sm:text-4xl">
            The LLM proposes.
            <br />
            <span className="text-muted">Statistics disposes.</span>
          </h1>
          <p className="m-0 mt-5 max-w-xl text-base leading-relaxed text-ink-2">
            <H /> is a research tool for Indian equities. A language model only translates claims into test
            specifications and writes explanations. Every number comes from a deterministic statistical
            engine, and every explanation is checked so that it quotes only numbers the engine produced.
          </p>
          <div className="mt-8 flex flex-wrap gap-3">
            <Link to="/verify"
              className="inline-flex min-h-11 items-center gap-2 rounded-lg bg-primary px-5 text-sm font-semibold text-on-primary no-underline transition-[background-color,box-shadow] duration-150 hover:bg-primary-hover hover:shadow-glow">
              Test a claim <ArrowRight size={16} aria-hidden="true" />
            </Link>
            <Link to="/critic"
              className="inline-flex min-h-11 items-center gap-2 rounded-lg border border-line-strong bg-elevated px-5 text-sm font-semibold text-ink no-underline transition-colors duration-150 hover:border-faint">
              Review a backtest
            </Link>
          </div>
          {meta && (
            <dl className="m-0 mt-10 flex flex-wrap gap-x-8 gap-y-3 border-t border-line pt-5 text-xs">
              <Fact k="Engine" v={meta.engine_version} mono />
              <Fact k="Verdict rules" v={meta.rules_version} mono />
              {fresh?.prices_last_date && <Fact k="Prices through" v={fmtDate(fresh.prices_last_date)} mono />}
            </dl>
          )}
        </div>
        <Scene3DCard
          label="The null hypothesis, as a surface"
          Scene={NullTerrain3D}
          fallback={<NullCurve2D />}
          summary={(view) =>
            view === "3d" ? (
              <>
                Each curve is the distribution a test statistic follows when a claim is false (<H /> true):
                Student’s t from 2 degrees of freedom at the back to the normal at the front. The shaded tails
                are the 5% rejection regions. With less data the tails are heavier, so rejecting <H /> takes a
                bigger statistic: <span className="num text-ink-2">±4.30</span> at the back,{" "}
                <span className="num text-ink-2">±1.96</span> at the front.
              </>
            ) : (
              <>
                The distribution a test statistic follows when a claim is false (<H /> true). A two-sided 5%
                test rejects <H /> only in the shaded tails, beyond{" "}
                <span className="num text-ink-2">±1.96</span>: a result that far out would happen by luck
                one time in twenty.
              </>
            )
          }
        />
      </section>

      {/* ------------------------------------------------ modules */}
      <section aria-labelledby="modules">
        <div className="mb-5 flex items-end justify-between gap-4">
          <h2 id="modules" className="eyebrow m-0">Three modules, one engine</h2>
        </div>
        <div className="stagger grid gap-5 md:grid-cols-3">
          {MODULES.map((m) => {
            const Icon = icon(m.to);
            return (
              <Link key={m.to} to={m.to} className="card card-link group flex flex-col p-6 text-ink no-underline">
                <div className="flex items-center justify-between">
                  <span className="grid h-10 w-10 place-items-center rounded-lg border border-primary-line bg-primary-soft text-primary-ink">
                    <Icon size={19} aria-hidden="true" />
                  </span>
                  <span className="num text-2xs font-semibold tracking-wider text-muted uppercase">Module {m.letter}</span>
                </div>
                <h3 className="m-0 mt-5 text-base font-semibold">{m.name}</h3>
                <p className="m-0 mt-2 text-13 leading-relaxed text-muted">{m.blurb}</p>
                <ul className="m-0 mt-5 list-none space-y-2 border-t border-line p-0 pt-4 text-13 text-ink-2">
                  {m.points.map((p) => (
                    <li key={p} className="flex gap-2">
                      <Check size={15} aria-hidden="true" className="mt-0.5 shrink-0 text-primary-ink" />
                      {p}
                    </li>
                  ))}
                </ul>
                <span className="mt-auto flex items-center gap-1.5 pt-6 text-13 font-semibold text-primary-ink">
                  Open
                  <ArrowRight size={15} aria-hidden="true" className="transition-transform duration-200 group-hover:translate-x-1" />
                </span>
              </Link>
            );
          })}
        </div>
      </section>

      {/* ------------------------------------------------ pipeline */}
      <section aria-labelledby="pipeline">
        <h2 id="pipeline" className="eyebrow m-0 mb-5">How a claim is tested</h2>
        <ol className="m-0 grid list-none gap-px overflow-hidden rounded-card border border-line bg-line p-0 sm:grid-cols-2 lg:grid-cols-6">
          {PIPELINE.map((p, i) => (
            <li key={p.step} className="relative bg-surface p-4">
              {p.who === "Engine" && <span aria-hidden="true" className="absolute inset-x-0 top-0 h-px bg-primary/60" />}
              <div className="flex items-center justify-between gap-2">
                <span className="num text-xs text-muted">0{i + 1}</span>
                <Tag tone={p.who === "Engine" ? "primary" : "accent"}>{p.who}</Tag>
              </div>
              <div className="mt-3 text-sm font-semibold text-ink">{p.step}</div>
              <p className="m-0 mt-1 text-xs leading-relaxed text-muted">{p.text}</p>
            </li>
          ))}
        </ol>
        <p className="m-0 mt-4 max-w-4xl text-13 leading-relaxed text-muted">
          The language model takes part in two steps and produces no numbers in either. If its explanation
          quotes a number that is not in the results, the explanation is dropped and the verdict stands.
        </p>
      </section>

      {/* ------------------------------------------------ data */}
      <Card title="Data freshness" subtitle="What the engine can see right now. Tests never use data after these dates.">
        {error && <ErrorBox message={error} />}
        {!error && !fresh && <SkeletonLines rows={2} />}
        {fresh && (
          <>
            <div className="stagger grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
              <Stat label="Prices through"
                value={fresh.prices_last_date ? fmtDate(fresh.prices_last_date) : "no data yet"}
                hint={`${fresh.n_symbols_with_prices ?? 0} stocks`} />
              <Stat label="India VIX through" value={fmtDate(fresh.macro_last_dates?.["INDIA VIX"])} />
              <Stat label="Factor returns through" value={fmtDate(fresh.macro_last_dates?.IIMA_SMB)}
                hint="IIM Ahmedabad library (published with a lag)" />
              <Stat label="Earnings through" value={fmtDate(fresh.earnings_last_available)} />
            </div>
            <dl className="m-0 mt-6 flex flex-wrap gap-x-10 gap-y-4 border-t border-line pt-4 text-sm">
              <Fact k="Last ingestion"
                v={lastIngest
                  ? `${lastIngest.job} — ${lastIngest.status} (${fmtDateTime(lastIngest.finished_at ?? lastIngest.started_at)})`
                  : "none yet: seed the database with `make seed`"} />
              {meta && (
                <Fact k="Language model" mono
                  v={`${meta.llm.provider}/${meta.llm.model}${meta.llm.available ? "" : " (not reachable — claims can still be tested by specifying the test directly)"}`} />
              )}
            </dl>
          </>
        )}
      </Card>
      {/* The "not investment advice" notice is in the footer of every page, this one included. */}
    </div>
  );
}

function Fact({ k, v, mono }: { k: string; v: string; mono?: boolean }) {
  return (
    <div>
      <dt className="text-xs font-medium text-muted">{k}</dt>
      <dd className={`m-0 mt-1 text-ink ${mono ? "num" : ""}`}>{v}</dd>
    </div>
  );
}
