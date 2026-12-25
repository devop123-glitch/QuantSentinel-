// The 2D fallback for the null-terrain scene: the standard normal with its two 2.5% rejection
// tails, drawn from its formula. Used on narrow screens, low-power devices, with
// prefers-reduced-motion, and whenever the viewer picks "2D".

const X = (z: number) => 210 + z * 56;
const Y = (z: number) => 178 - Math.exp((-z * z) / 2) * 140;
function bell(from: number, to: number, closed: boolean): string {
  const pts: string[] = [];
  for (let z = from; z <= to + 1e-9; z += 0.05) pts.push(`${X(z).toFixed(1)},${Y(z).toFixed(1)}`);
  const d = `M${pts.join(" L")}`;
  return closed ? `${d} L${X(to).toFixed(1)},178 L${X(from).toFixed(1)},178 Z` : d;
}
const Z_CRIT = 1.96; // two-sided 5% test

export default function NullCurve2D() {
  return (
    <svg viewBox="0 22 420 202" className="h-auto w-full max-w-lg" aria-hidden="true">
      <defs>
        <linearGradient id="null2d-tail" x1="0" x2="0" y1="0" y2="1">
          <stop offset="0%" stopColor="var(--color-chart-region)" stopOpacity="0.45" />
          <stop offset="100%" stopColor="var(--color-chart-region)" stopOpacity="0.12" />
        </linearGradient>
      </defs>
      <path d={bell(-Z_CRIT, Z_CRIT, true)} fill="var(--color-chart-neutral)" fillOpacity="0.08" />
      <path d={bell(-3.6, -Z_CRIT, true)} fill="url(#null2d-tail)" />
      <path d={bell(Z_CRIT, 3.6, true)} fill="url(#null2d-tail)" />
      <path d={bell(-3.6, 3.6, false)} fill="none" stroke="var(--color-series-1)" strokeWidth="1.75" strokeLinejoin="round" />
      <line x1="8" x2="412" y1="178" y2="178" stroke="var(--color-line-strong)" />
      {[-Z_CRIT, Z_CRIT].map((z) => (
        <line key={z} x1={X(z)} x2={X(z)} y1="100" y2="184" stroke="var(--color-faint)" strokeDasharray="3 4" />
      ))}
      <g fill="var(--color-muted)" fontSize="11" textAnchor="middle" fontFamily="var(--font-mono)">
        <text x={X(-Z_CRIT)} y="200">−1.96</text>
        <text x={X(Z_CRIT)} y="200">+1.96</text>
      </g>
      <g fontSize="12" textAnchor="middle" fontFamily="var(--font-sans)">
        <text x={X(0)} y="118" fill="var(--color-ink)" fontWeight="600">fail to reject H₀</text>
        <text x={X(0)} y="136" fill="var(--color-muted)" fontFamily="var(--font-mono)" fontSize="11">95%</text>
        <text x={X(-2.8)} y="136" fill="var(--color-primary-ink)" fontWeight="600">reject H₀</text>
        <text x={X(-2.8)} y="152" fill="var(--color-muted)" fontFamily="var(--font-mono)" fontSize="11">2.5%</text>
        <text x={X(2.8)} y="136" fill="var(--color-primary-ink)" fontWeight="600">reject H₀</text>
        <text x={X(2.8)} y="152" fill="var(--color-muted)" fontFamily="var(--font-mono)" fontSize="11">2.5%</text>
      </g>
      <text x="210" y="219" textAnchor="middle" fontSize="11" fill="var(--color-muted)" fontFamily="var(--font-sans)">
        test statistic if the claim were false
      </text>
    </svg>
  );
}
