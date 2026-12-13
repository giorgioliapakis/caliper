/* Axis helpers for IntervalBar. Plain functions (no "use client"), so Server
 * Components can compute a shared domain before rendering the bars. */

export type IntervalDomain = readonly [number, number];

/** A domain that fits every interval plus any `include` values, rounded out to `step`. */
export function intervalDomain(
  values: { low: number; high: number }[],
  { step = 1, include = [] as number[] } = {},
): IntervalDomain {
  const lows = [...values.map((v) => v.low), ...include];
  const highs = [...values.map((v) => v.high), ...include];
  const min = Math.floor(Math.min(...lows) / step) * step;
  const max = Math.ceil(Math.max(...highs) / step) * step;
  return [min, max === min ? min + step : max];
}

/** Round tick values (1, 2, 2.5 or 5 × 10ⁿ apart) across a domain. */
export function intervalTicks([min, max]: IntervalDomain, count = 5) {
  const raw = (max - min) / Math.max(count - 1, 1);
  const mag = 10 ** Math.floor(Math.log10(raw || 1));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw) ?? raw;
  const ticks: number[] = [];
  for (let v = Math.ceil(min / step) * step; v <= max + 1e-9; v += step) ticks.push(Number(v.toFixed(6)));
  return ticks;
}

/** Decimal places needed to show every tick distinctly (at most 2). */
export function tickDigits(ticks: number[]) {
  return Math.min(2, Math.max(0, ...ticks.map((t) => (String(t).split(".")[1] ?? "").length)));
}
