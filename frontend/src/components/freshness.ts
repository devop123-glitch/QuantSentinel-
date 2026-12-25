// /data/freshness is read by the top bar on every page and by the landing page. One request per
// page load serves both; a failed request is forgotten so the next caller tries again.

import { useEffect, useState } from "react";

import { api } from "../api";

// eslint-disable-next-line @typescript-eslint/no-explicit-any
type Freshness = Record<string, any>;

let pending: Promise<Freshness> | null = null;

export function loadFreshness(): Promise<Freshness> {
  pending ??= api.freshness().catch((e: unknown) => {
    pending = null;
    throw e;
  });
  return pending;
}

/** The freshness document, or null while loading or if the API cannot be reached. */
export function useFreshness(): Freshness | null {
  const [fresh, setFresh] = useState<Freshness | null>(null);
  useEffect(() => {
    let live = true;
    loadFreshness().then((f) => live && setFresh(f)).catch(() => undefined);
    return () => {
      live = false;
    };
  }, []);
  return fresh;
}
