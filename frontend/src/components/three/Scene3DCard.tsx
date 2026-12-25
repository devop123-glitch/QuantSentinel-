// A card that holds a 3D scene next to its 2D twin, with a "2D / 3D" switch.
//
// Rules (from the brief, and why):
// - The 3D scene is lazy-loaded and shows a shimmer skeleton until its code arrives, so it
//   never delays the page's first paint or its data.
// - 2D is the default on narrow screens (< 768px), on low-power devices (≤ 2 CPU cores or
//   Save-Data on), and with prefers-reduced-motion. Narrow screens get no switch at all.
// - With prefers-reduced-motion, a viewer who picks 3D anyway gets a still frame.
// - The scene is decoration of an idea; the text summary under it carries the same content
//   for screen readers and for anyone who skips the picture.

import { Box, Square } from "lucide-react";
import {
  type ComponentType, type LazyExoticComponent, type ReactNode, Suspense, useEffect, useState,
} from "react";

import { prefersReducedMotion } from "../../theme";

export interface SceneProps {
  still?: boolean;
  className?: string;
}

const NARROW = "(max-width: 767px)";

function lowPower(): boolean {
  const nav = navigator as Navigator & { connection?: { saveData?: boolean } };
  return (nav.hardwareConcurrency ?? 8) <= 2 || nav.connection?.saveData === true;
}

function useMedia(query: string): boolean {
  const [matches, setMatches] = useState(() => window.matchMedia(query).matches);
  useEffect(() => {
    const m = window.matchMedia(query);
    const on = () => setMatches(m.matches);
    m.addEventListener("change", on);
    return () => m.removeEventListener("change", on);
  }, [query]);
  return matches;
}

export function Scene3DCard({
  label, summary, Scene, fallback, height = 340, footer,
}: {
  /** Accessible name of the picture. */
  label: string;
  /** The same content in words, shown under the picture: one text, or one per view. */
  summary: ReactNode | ((view: "2d" | "3d") => ReactNode);
  Scene: LazyExoticComponent<ComponentType<SceneProps>>;
  fallback: ReactNode;
  height?: number;
  footer?: ReactNode;
}) {
  const narrow = useMedia(NARROW);
  const reduced = useMedia("(prefers-reduced-motion: reduce)");
  const [mode, setMode] = useState<"2d" | "3d">(() =>
    window.matchMedia(NARROW).matches || prefersReducedMotion() || lowPower() ? "2d" : "3d");
  const show3d = mode === "3d" && !narrow;

  return (
    <figure className="card relative m-0 overflow-hidden">
      <div className="flex items-center justify-between gap-3 border-b border-line px-4 py-2.5">
        <figcaption className="eyebrow">{label}</figcaption>
        {!narrow && (
          <div role="group" aria-label="View" className="flex rounded-md border border-line bg-inset p-0.5">
            {(["2d", "3d"] as const).map((m) => (
              <button key={m} type="button" aria-pressed={mode === m} onClick={() => setMode(m)}
                className={`inline-flex h-6 cursor-pointer items-center gap-1 rounded px-2 font-mono text-2xs font-semibold uppercase transition-colors duration-150 ${
                  mode === m ? "bg-elevated text-ink shadow-[inset_0_0_0_1px_var(--color-line-strong)]" : "text-muted hover:text-ink"
                }`}>
                {m === "2d" ? <Square size={11} aria-hidden="true" /> : <Box size={11} aria-hidden="true" />}
                {m}
              </button>
            ))}
          </div>
        )}
      </div>
      <div role="img" aria-label={label} className="relative bg-surface" style={{ height: narrow ? 220 : height }}>
        {show3d ? (
          <Suspense fallback={<div className="skeleton absolute inset-4" aria-label="Loading the 3D view" />}>
            <Scene still={reduced} className="animate-fade" />
          </Suspense>
        ) : (
          <div className="flex h-full animate-fade items-center justify-center px-6">{fallback}</div>
        )}
      </div>
      <div className="border-t border-line px-4 py-3 text-xs leading-relaxed text-muted">
        {typeof summary === "function" ? summary(show3d ? "3d" : "2d") : summary}
      </div>
      {footer}
    </figure>
  );
}
