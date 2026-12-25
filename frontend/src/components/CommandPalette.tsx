// Command palette (Ctrl/⌘ K, or "/"): jump to a page, change a display setting, or open a stock
// in the Stock Lens. Stock search uses the same /stocks/search endpoint as the Lens page.
//
// Accessibility: a modal dialog whose only focusable element is the input (a combobox); the
// options are announced through aria-activedescendant, so arrow keys move the highlight while
// typing continues to work. Esc or a click outside closes it and focus returns where it was.

import {
  ArrowRight, ChartLine, Contrast, CornerDownLeft, FileClock, FlaskConical, House, type LucideIcon, Moon,
  PanelLeft, Rows3, Search, ShieldCheck, Sun,
} from "lucide-react";
import { useEffect, useId, useMemo, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";

import { api } from "../api";
import {
  setCvd, setDensity, setSidebar, setTheme, useCvd, useDensity, useSidebar, useTheme,
} from "../theme";

interface Item {
  id: string;
  group: "Pages" | "Display" | "Stocks";
  label: string;
  hint?: string;
  keywords?: string;
  icon: LucideIcon;
  run: () => void;
}

export const PAGES: { to: string; label: string; short: string; icon: LucideIcon; module?: string; keywords: string }[] = [
  { to: "/", label: "Overview", short: "Home", icon: House, keywords: "home landing data freshness" },
  { to: "/verify", label: "Hypothesis Verifier", short: "Verifier", icon: FlaskConical, module: "A", keywords: "claim test hypothesis" },
  { to: "/critic", label: "Backtest Critic", short: "Critic", icon: ShieldCheck, module: "B", keywords: "strategy code sharpe overfitting" },
  { to: "/lens", label: "Stock Lens", short: "Lens", icon: ChartLine, module: "C", keywords: "stock event study beta" },
  { to: "/history", label: "History", short: "History", icon: FileClock, keywords: "ledger fdr watchlist record" },
];

export function CommandPalette({ open, onClose }: { open: boolean; onClose: () => void }) {
  const navigate = useNavigate();
  const theme = useTheme();
  const cvd = useCvd();
  const density = useDensity();
  const sidebar = useSidebar();
  const [query, setQuery] = useState("");
  const [active, setActive] = useState(0);
  const [stocks, setStocks] = useState<{ symbol: string; name: string | null }[]>([]);
  const inputRef = useRef<HTMLInputElement>(null);
  const returnFocus = useRef<HTMLElement | null>(null);
  const listId = useId();

  // Open: remember focus, reset, focus the input. Close: give focus back.
  useEffect(() => {
    if (open) {
      returnFocus.current = document.activeElement as HTMLElement | null;
      setQuery("");
      setActive(0);
      setStocks([]);
      requestAnimationFrame(() => inputRef.current?.focus());
    } else {
      returnFocus.current?.focus?.();
    }
  }, [open]);

  // Stock search, debounced like the Lens page.
  useEffect(() => {
    const q = query.trim();
    if (!open || q.length < 1) {
      setStocks([]);
      return;
    }
    const t = window.setTimeout(() => {
      api.searchStocks(q).then((r) => setStocks(r.slice(0, 6))).catch(() => setStocks([]));
    }, 150);
    return () => window.clearTimeout(t);
  }, [query, open]);

  const items = useMemo<Item[]>(() => {
    const go = (to: string) => () => navigate(to);
    const all: Item[] = [
      ...PAGES.map((p) => ({
        id: `page-${p.to}`, group: "Pages" as const, label: p.label, icon: p.icon, keywords: p.keywords,
        hint: p.module ? `Module ${p.module}` : undefined, run: go(p.to),
      })),
      {
        id: "theme", group: "Display", icon: theme === "dark" ? Sun : Moon, keywords: "dark light mode",
        label: `Switch to ${theme === "dark" ? "light" : "dark"} theme`, run: () => setTheme(theme === "dark" ? "light" : "dark"),
      },
      {
        id: "cvd", group: "Display", icon: Contrast, keywords: "colour color blind deuteranopia accessibility",
        label: cvd ? "Use standard decision colours" : "Use colour-blind-safe decision colours (blue / orange)",
        run: () => setCvd(!cvd),
      },
      {
        id: "density", group: "Display", icon: Rows3, keywords: "table compact rows",
        label: density === "compact" ? "Comfortable table rows" : "Compact table rows",
        run: () => setDensity(density === "compact" ? "comfortable" : "compact"),
      },
      {
        id: "sidebar", group: "Display", icon: PanelLeft, keywords: "navigation menu",
        label: sidebar === "collapsed" ? "Expand the sidebar" : "Collapse the sidebar",
        run: () => setSidebar(sidebar === "collapsed" ? "expanded" : "collapsed"),
      },
    ];
    const q = query.trim().toLowerCase();
    const matched = q ? all.filter((i) => `${i.label} ${i.keywords ?? ""}`.toLowerCase().includes(q)) : all;
    const stockItems: Item[] = stocks.map((s) => ({
      id: `stock-${s.symbol}`, group: "Stocks", label: s.symbol, hint: s.name ?? undefined, icon: ChartLine,
      run: go(`/lens/${s.symbol}`),
    }));
    // Stocks first when the query looks like a ticker search, pages first otherwise.
    return stockItems.length && matched.length < 3 ? [...stockItems, ...matched] : [...matched, ...stockItems];
  }, [query, stocks, theme, cvd, density, sidebar, navigate]);

  useEffect(() => setActive(0), [items.length]);

  if (!open) return null;

  const runItem = (item: Item | undefined) => {
    if (!item) return;
    onClose();
    item.run();
  };

  const onKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === "ArrowDown") {
      e.preventDefault();
      setActive((a) => (items.length ? (a + 1) % items.length : 0));
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      setActive((a) => (items.length ? (a - 1 + items.length) % items.length : 0));
    } else if (e.key === "Enter") {
      e.preventDefault();
      runItem(items[active]);
    } else if (e.key === "Escape") {
      e.preventDefault();
      onClose();
    } else if (e.key === "Tab") {
      e.preventDefault(); // the input is the dialog's only stop
    }
  };

  let lastGroup = "";
  return (
    <div className="fixed inset-0 z-50 flex items-start justify-center bg-page/70 px-4 pt-[12vh] backdrop-blur-sm animate-fade"
      onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div role="dialog" aria-modal="true" aria-label="Command palette"
        className="w-full max-w-xl overflow-hidden rounded-card border border-line-strong bg-elevated shadow-pop animate-rise">
        <div className="flex items-center gap-3 border-b border-line px-4">
          <Search size={16} aria-hidden="true" className="shrink-0 text-muted" />
          <input ref={inputRef} value={query} onChange={(e) => setQuery(e.target.value)} onKeyDown={onKeyDown}
            role="combobox" aria-expanded="true" aria-controls={listId} aria-autocomplete="list"
            aria-activedescendant={items[active] ? `${listId}-${items[active].id}` : undefined}
            aria-label="Search pages, settings and stocks"
            placeholder="Search pages, settings, or a stock symbol…"
            className="h-12 min-w-0 flex-1 bg-transparent text-sm text-ink outline-none placeholder:text-muted" />
          <span className="kbd">Esc</span>
        </div>
        <ul id={listId} role="listbox" aria-label="Results" className="m-0 max-h-[50vh] list-none overflow-y-auto p-2">
          {items.length === 0 && (
            <li className="px-3 py-6 text-center text-13 text-muted">No match. Try a page name or a stock symbol.</li>
          )}
          {items.map((item, i) => {
            const header = item.group !== lastGroup ? item.group : null;
            lastGroup = item.group;
            return (
              <li key={item.id} role="presentation">
                {header && <div className="eyebrow px-3 pt-3 pb-1.5" aria-hidden="true">{header}</div>}
                <div id={`${listId}-${item.id}`} role="option" aria-selected={i === active}
                  onMouseMove={() => setActive(i)} onClick={() => runItem(item)}
                  className={`flex min-h-10 cursor-pointer items-center gap-3 rounded-md px-3 text-13 ${
                    i === active ? "bg-primary-soft text-ink" : "text-ink-2"
                  }`}>
                  <item.icon size={15} aria-hidden="true" className={i === active ? "text-primary-ink" : "text-muted"} />
                  <span className={`min-w-0 truncate ${item.group === "Stocks" ? "num font-semibold" : ""}`}>{item.label}</span>
                  {item.hint && <span className="min-w-0 flex-1 truncate text-xs text-muted">{item.hint}</span>}
                  {i === active
                    ? <CornerDownLeft size={13} aria-hidden="true" className="ml-auto shrink-0 text-muted" />
                    : <ArrowRight size={13} aria-hidden="true" className="ml-auto shrink-0 text-transparent" />}
                </div>
              </li>
            );
          })}
        </ul>
        <div className="flex items-center gap-4 border-t border-line px-4 py-2 text-2xs text-muted">
          <span className="flex items-center gap-1.5"><span className="kbd">↑</span><span className="kbd">↓</span> move</span>
          <span className="flex items-center gap-1.5"><span className="kbd">↵</span> open</span>
          <span className="ml-auto">Stocks search the NSE universe in the database</span>
        </div>
      </div>
    </div>
  );
}
