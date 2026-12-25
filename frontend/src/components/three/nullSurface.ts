// The geometry behind the landing-page scene: Student's t densities for a range of degrees of
// freedom, ending in the standard normal. This is an illustration of what H₀ means, drawn from
// formulas; it is not a result and shows no engine number (the critical values are textbook
// constants, the same kind as the ±1.96 the 2D version always showed).

/** Two-sided 5% critical values t(0.975, ν): standard table values. `nu: null` is the normal. */
export const ROWS: { nu: number | null; crit: number }[] = [
  { nu: 2, crit: 4.303 },
  { nu: 3, crit: 3.182 },
  { nu: 4, crit: 2.776 },
  { nu: 5, crit: 2.571 },
  { nu: 6, crit: 2.447 },
  { nu: 8, crit: 2.306 },
  { nu: 10, crit: 2.228 },
  { nu: 12, crit: 2.179 },
  { nu: 15, crit: 2.131 },
  { nu: 20, crit: 2.086 },
  { nu: 30, crit: 2.042 },
  { nu: 60, crit: 2.0 },
  { nu: 120, crit: 1.98 },
  { nu: null, crit: 1.96 },
];

export const X_MAX = 5;

// Lanczos approximation of ln Γ(z) (g = 7, n = 9), accurate to ~1e-15 for z > 0.5.
const LANCZOS = [
  0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059,
  12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7,
];
function lnGamma(z: number): number {
  if (z < 0.5) return Math.log(Math.PI / Math.sin(Math.PI * z)) - lnGamma(1 - z);
  const x = z - 1;
  let a = LANCZOS[0];
  const t = x + 7.5;
  for (let i = 1; i < 9; i++) a += LANCZOS[i] / (x + i);
  return 0.5 * Math.log(2 * Math.PI) + (x + 0.5) * Math.log(t) - t + Math.log(a);
}

/** Density of Student's t with ν degrees of freedom (ν = null: the standard normal). */
export function density(x: number, nu: number | null): number {
  if (nu === null) return Math.exp((-x * x) / 2) / Math.sqrt(2 * Math.PI);
  const logC = lnGamma((nu + 1) / 2) - lnGamma(nu / 2) - 0.5 * Math.log(nu * Math.PI);
  return Math.exp(logC - ((nu + 1) / 2) * Math.log(1 + (x * x) / nu));
}

/** One sampled curve per row: `xs` shared, `ys[row][k]` the density at xs[k]. */
export function sampleSurface(points = 161): { xs: number[]; ys: number[][] } {
  const xs = Array.from({ length: points }, (_, k) => -X_MAX + (2 * X_MAX * k) / (points - 1));
  const ys = ROWS.map((r) => xs.map((x) => density(x, r.nu)));
  return { xs, ys };
}
