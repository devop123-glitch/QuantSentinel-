import { Contrast, Database, Moon, PanelLeftClose, PanelLeftOpen, Rows3, Rows4, Search, Sun } from "lucide-react";
import { lazy, Suspense, useEffect, useState } from "react";
import { NavLink, Route, Routes, useLocation } from "react-router-dom";

import { fmtDate } from "./api";
import { CommandPalette, PAGES } from "./components/CommandPalette";
import { useFreshness } from "./components/freshness";
import { Button, Disclaimer, ResultSkeleton, Spinner } from "./components/ui";
import Home from "./pages/Home";
import {
  setCvd, setDensity, setSidebar, setTheme, useCvd, useDensity, useSidebar, useTheme,
} from "./theme";

// Code splitting: the landing page ships without the chart library. Each module page (and
// Recharts with it) loads when first opened; the code editor (Monaco, ~3 MB) only on Critic.
const Verifier = lazy(() => import("./pages/Verifier"));
const Lens = lazy(() => import("./pages/Lens"));
const History = lazy(() => import("./pages/History"));
const Critic = lazy(() => import("./pages/Critic"));

const pageFallback = <ResultSkeleton label="Loading the page" />;

const IS_MAC = /Mac|iPhone|iPad/.test(navigator.platform || navigator.userAgent);

// ---------------------------------------------------------------- top bar pieces

/** NSE session by the clock: Mon–Fri, pre-open 09:00–09:15, regular 09:15–15:30 IST. It does
 *  not know exchange holidays, so it says "trading hours", not "market open". */
function sessionNow(now: Date): { label: string; live: boolean; time: string } {
  const ist = new Date(now.getTime() + (330 + now.getTimezoneOffset()) * 60_000);
  const day = ist.getDay();
  const mins = ist.getHours() * 60 + ist.getMinutes();
  const time = `${String(ist.getHours()).padStart(2, "0")}:${String(ist.getMinutes()).padStart(2, "0")}`;
  if (day === 0 || day === 6) return { label: "weekend", live: false, time };
  if (mins >= 540 && mins < 555) return { label: "pre-open", live: false, time };
  if (mins >= 555 && mins < 930) return { label: "trading hours", live: true, time };
  return { label: mins < 540 ? "before hours" : "after hours", live: false, time };
}

function MarketStatus() {
  const [now, setNow] = useState(() => new Date());
  useEffect(() => {
    const t = window.setInterval(() => setNow(new Date()), 30_000);
    return () => window.clearInterval(t);
  }, []);
  const s = sessionNow(now);
  return (
    <span title="By the clock: Mon–Fri 09:15–15:30 IST. Exchange holidays are not checked."
      className="inline-flex h-8 items-center gap-2 rounded-md border border-line bg-inset px-2.5 text-xs text-muted">
      <span aria-hidden="true" className="relative flex h-2 w-2">
        {s.live && <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-primary opacity-50" />}
        <span className={`relative inline-flex h-2 w-2 rounded-full ${s.live ? "bg-primary" : "bg-faint"}`} />
      </span>
      <span className="font-semibold text-ink-2">NSE</span>
      <span>{s.label}</span>
      <span className="num text-ink-2">{s.time} IST</span>
    </span>
  );
}

function DataThrough() {
  const fresh = useFreshness();
  if (!fresh?.prices_last_date) return null;
  return (
    <span title="Latest price date in the database. Tests never use data after it."
      className="inline-flex h-8 items-center gap-2 rounded-md border border-line bg-inset px-2.5 text-xs text-muted">
      <Database size={13} aria-hidden="true" />
      prices through <span className="num text-ink-2">{fmtDate(fresh.prices_last_date)}</span>
    </span>
  );
}

function DisplayToggles() {
  const theme = useTheme();
  const cvd = useCvd();
  const density = useDensity();
  const nextTheme = theme === "dark" ? "light" : "dark";
  return (
    <div className="flex items-center">
      <span className="hidden sm:contents">
        <Button kind="ghost" size="sm" onClick={() => setDensity(density === "compact" ? "comfortable" : "compact")}
          label={density === "compact" ? "Comfortable table rows" : "Compact table rows"}
          icon={density === "compact" ? <Rows3 size={16} aria-hidden="true" /> : <Rows4 size={16} aria-hidden="true" />} />
      </span>
      <button type="button" aria-pressed={cvd} onClick={() => setCvd(!cvd)}
        aria-label="Colour-blind-safe decision colours" title="Colour-blind-safe decision colours (blue / orange)"
        className={`inline-flex min-h-8 min-w-8 cursor-pointer items-center justify-center rounded-lg transition-colors duration-150 ${
          cvd ? "bg-primary-soft text-primary-ink" : "text-muted hover:bg-elevated hover:text-ink"
        }`}>
        <Contrast size={16} aria-hidden="true" />
      </button>
      <Button kind="ghost" size="sm" label={`Switch to ${nextTheme} theme`} onClick={() => setTheme(nextTheme)}
        icon={theme === "dark" ? <Sun size={16} aria-hidden="true" /> : <Moon size={16} aria-hidden="true" />} />
    </div>
  );
}

function Logo({ withName }: { withName?: boolean }) {
  return (
    <NavLink to="/" aria-label="H₀, the Null Hypothesis Engine: overview"
      className="flex shrink-0 items-center gap-2.5 text-ink no-underline">
      <span aria-hidden="true"
        className="flex h-8 w-8 items-center justify-center rounded-lg border border-primary-line bg-primary-soft font-mono text-sm font-bold text-primary-ink">
        H<sub className="text-[0.65em]">0</sub>
      </span>
      {withName && <span className="text-sm font-semibold tracking-tight whitespace-nowrap">Null Hypothesis Engine</span>}
    </NavLink>
  );
}

// ---------------------------------------------------------------- navigation

function Sidebar() {
  const expanded = useSidebar() === "expanded";
  return (
    <aside className={`fixed inset-y-0 left-0 z-40 hidden flex-col border-r border-line bg-surface/85 backdrop-blur-md transition-[width] duration-200 ease-out md:flex ${
      expanded ? "w-56" : "w-16"
    }`}>
      <div className={`flex h-14 items-center border-b border-line ${expanded ? "px-4" : "justify-center"}`}>
        <Logo withName={expanded} />
      </div>
      <nav aria-label="Main" className="flex flex-1 flex-col gap-1 p-3">
        {PAGES.map((p) => (
          <NavLink key={p.to} to={p.to} end={p.to === "/"} title={expanded ? undefined : p.label}
            className={({ isActive }) =>
              `group relative flex h-10 items-center gap-3 rounded-lg text-13 font-medium no-underline transition-colors duration-150 ${
                expanded ? "px-3" : "justify-center"
              } ${isActive ? "bg-primary-soft text-ink" : "text-muted hover:bg-elevated hover:text-ink"}`}>
            {({ isActive }) => (
              <>
                {/* The active page: a cyan bar on the left edge and a cyan icon. */}
                {isActive && <span aria-hidden="true" className="absolute top-2 bottom-2 -left-3 w-0.5 rounded-full bg-primary" />}
                <p.icon size={18} aria-hidden="true" className={isActive ? "text-primary-ink" : ""} />
                {expanded ? (
                  <span className="flex min-w-0 flex-1 items-center justify-between gap-2">
                    <span className="truncate">{p.label}</span>
                    {p.module && <span className="num text-2xs text-muted">{p.module}</span>}
                  </span>
                ) : (
                  <span className="sr-only">{p.label}</span>
                )}
              </>
            )}
          </NavLink>
        ))}
      </nav>
      <div className={`border-t border-line p-3 ${expanded ? "" : "flex justify-center"}`}>
        <button type="button" onClick={() => setSidebar(expanded ? "collapsed" : "expanded")}
          aria-label={expanded ? "Collapse the sidebar" : "Expand the sidebar"} aria-expanded={expanded}
          title={expanded ? "Collapse" : "Expand"}
          className={`flex h-9 cursor-pointer items-center gap-3 rounded-lg text-13 text-muted transition-colors duration-150 hover:bg-elevated hover:text-ink ${
            expanded ? "w-full px-3" : "w-10 justify-center"
          }`}>
          {expanded ? <PanelLeftClose size={17} aria-hidden="true" /> : <PanelLeftOpen size={17} aria-hidden="true" />}
          {expanded && "Collapse"}
        </button>
      </div>
    </aside>
  );
}

/** Phones: the same five destinations as a bottom tab bar, within thumb reach. */
function MobileNav() {
  return (
    <nav aria-label="Main" className="fixed inset-x-0 bottom-0 z-40 grid grid-cols-5 border-t border-line bg-surface/90 pb-[env(safe-area-inset-bottom)] backdrop-blur-md md:hidden">
      {PAGES.map((p) => (
        <NavLink key={p.to} to={p.to} end={p.to === "/"}
          className={({ isActive }) =>
            `flex min-h-14 flex-col items-center justify-center gap-1 text-2xs font-medium no-underline ${
              isActive ? "text-primary-ink" : "text-muted"
            }`}>
          <p.icon size={18} aria-hidden="true" />
          {p.short}
        </NavLink>
      ))}
    </nav>
  );
}

function TopBar({ onSearch }: { onSearch: () => void }) {
  return (
    <header className="sticky top-0 z-30 border-b border-line bg-page/80 backdrop-blur-md">
      <div className="flex h-14 items-center gap-3 px-4 sm:px-6">
        <span className="md:hidden"><Logo /></span>
        <button type="button" onClick={onSearch} aria-label="Search pages, settings and stocks" aria-haspopup="dialog"
          className="flex h-9 min-w-0 flex-1 cursor-pointer items-center gap-2.5 rounded-lg border border-line bg-inset px-3 text-13 text-muted transition-colors duration-150 hover:border-line-strong hover:text-ink-2 sm:max-w-md">
          <Search size={15} aria-hidden="true" className="shrink-0" />
          <span className="truncate">Search stocks, pages, settings…</span>
          <span className="ml-auto hidden items-center gap-1 sm:flex" aria-hidden="true">
            <span className="kbd">{IS_MAC ? "⌘" : "Ctrl"}</span><span className="kbd">K</span>
          </span>
        </button>
        <div className="ml-auto flex items-center gap-2">
          <span className="hidden lg:contents"><MarketStatus /></span>
          <span className="hidden xl:contents"><DataThrough /></span>
          <DisplayToggles />
        </div>
      </div>
    </header>
  );
}

// ---------------------------------------------------------------- app

export default function App() {
  const [paletteOpen, setPaletteOpen] = useState(false);
  const expanded = useSidebar() === "expanded";
  const location = useLocation();
  // Fade between sections, but not between two stocks in the Lens (same page, new data).
  const section = location.pathname.split("/")[1] ?? "";

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const typing = e.target instanceof HTMLElement && e.target.closest("input, textarea, select, [contenteditable], .monaco-editor");
      if ((e.key === "k" || e.key === "K") && (e.metaKey || e.ctrlKey)) {
        e.preventDefault();
        setPaletteOpen((o) => !o);
      } else if (e.key === "/" && !typing) {
        e.preventDefault();
        setPaletteOpen(true);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  return (
    <div className="min-h-screen">
      <div className="app-texture" aria-hidden="true" />
      <a href="#main"
        className="sr-only focus:not-sr-only focus:fixed focus:top-2 focus:left-2 focus:z-[60] focus:rounded-lg focus:bg-elevated focus:px-4 focus:py-2 focus:text-sm focus:font-semibold focus:text-ink focus:shadow-pop">
        Skip to content
      </a>
      <Sidebar />
      <div className={`flex min-h-screen flex-col pb-16 transition-[padding] duration-200 ease-out md:pb-0 ${expanded ? "md:pl-56" : "md:pl-16"}`}>
        <TopBar onSearch={() => setPaletteOpen(true)} />
        <main id="main" className="mx-auto w-full max-w-[1920px] flex-1 px-4 py-6 sm:px-6 lg:py-8 2xl:px-8">
          <div key={section} className="animate-fade">
            <Suspense fallback={pageFallback}>
              <Routes>
                <Route path="/" element={<Home />} />
                <Route path="/verify" element={<Verifier />} />
                <Route
                  path="/critic"
                  element={
                    <Suspense
                      fallback={
                        <p className="flex items-center gap-2 text-sm text-muted">
                          <Spinner /> Loading the code editor…
                        </p>
                      }
                    >
                      <Critic />
                    </Suspense>
                  }
                />
                <Route path="/lens" element={<Lens />} />
                <Route path="/lens/:symbol" element={<Lens />} />
                <Route path="/history" element={<History />} />
                <Route path="*" element={<p className="text-muted">Page not found.</p>} />
              </Routes>
            </Suspense>
          </div>
        </main>
        <footer className="border-t border-line">
          <div className="mx-auto flex max-w-[1920px] flex-col gap-3 px-4 py-6 sm:flex-row sm:items-start sm:justify-between sm:gap-8 sm:px-6 2xl:px-8">
            <div className="max-w-3xl">
              <Disclaimer />
            </div>
            <p className="m-0 shrink-0 text-xs text-muted">
              <span className="font-mono font-semibold text-ink-2">H<sub className="text-[0.7em]">0</sub></span> · The LLM proposes. Statistics disposes.
            </p>
          </div>
        </footer>
      </div>
      <MobileNav />
      <CommandPalette open={paletteOpen} onClose={() => setPaletteOpen(false)} />
    </div>
  );
}
