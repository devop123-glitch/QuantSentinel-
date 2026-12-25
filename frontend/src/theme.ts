// Display preferences: theme, colour-vision mode and table density. Each one is written to an
// attribute on <html> (data-theme, data-cvd, data-density) that tokens.css / index.css read, so
// switching one is a single attribute change and no component re-renders to restyle.
// Choices are remembered in this browser; if storage is blocked they still apply for the visit.

import { useSyncExternalStore } from "react";

export type Theme = "light" | "dark";
export type Density = "comfortable" | "compact";

interface Prefs {
  theme: Theme;
  cvd: boolean;
  density: Density;
  sidebar: "collapsed" | "expanded";
}

// The app is dark-first: dark is the default whatever the operating system says (D-067).
const DEFAULTS: Prefs = { theme: "dark", cvd: false, density: "comfortable", sidebar: "collapsed" };
const KEY = "h0-prefs";
const LEGACY_THEME_KEY = "h0-theme";

const listeners = new Set<() => void>();
let prefs: Prefs = load();

function load(): Prefs {
  try {
    const raw = window.localStorage.getItem(KEY);
    const parsed = raw ? (JSON.parse(raw) as Partial<Prefs>) : {};
    // Keep the theme a visitor picked before preferences were grouped under one key.
    const legacy = window.localStorage.getItem(LEGACY_THEME_KEY);
    if (!parsed.theme && (legacy === "light" || legacy === "dark")) parsed.theme = legacy;
    return {
      theme: parsed.theme === "light" ? "light" : "dark",
      cvd: parsed.cvd === true,
      density: parsed.density === "compact" ? "compact" : "comfortable",
      sidebar: parsed.sidebar === "expanded" ? "expanded" : "collapsed",
    };
  } catch {
    return { ...DEFAULTS }; // storage blocked (private window)
  }
}

function apply(): void {
  const root = document.documentElement;
  root.dataset.theme = prefs.theme;
  root.dataset.cvd = prefs.cvd ? "on" : "off";
  root.dataset.density = prefs.density;
  listeners.forEach((l) => l());
}

/** Call once before the first render so the page never flashes the wrong theme. */
export function initTheme(): void {
  apply();
}

function update(patch: Partial<Prefs>): void {
  prefs = { ...prefs, ...patch };
  try {
    window.localStorage.setItem(KEY, JSON.stringify(prefs));
  } catch {
    // Not persisted, but still applied for this visit.
  }
  apply();
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

export const setTheme = (theme: Theme) => update({ theme });
export const setCvd = (cvd: boolean) => update({ cvd });
export const setDensity = (density: Density) => update({ density });
export const setSidebar = (sidebar: Prefs["sidebar"]) => update({ sidebar });

export const useTheme = (): Theme => useSyncExternalStore(subscribe, () => prefs.theme);
export const useCvd = (): boolean => useSyncExternalStore(subscribe, () => prefs.cvd);
export const useDensity = (): Density => useSyncExternalStore(subscribe, () => prefs.density);
export const useSidebar = (): Prefs["sidebar"] => useSyncExternalStore(subscribe, () => prefs.sidebar);

/** True when the user asked the system for less motion. Read live, so a change applies at once. */
export function prefersReducedMotion(): boolean {
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}
