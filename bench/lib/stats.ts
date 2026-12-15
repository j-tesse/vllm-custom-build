export function mean(xs: number[]): number | null {
  return xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : null;
}

/** Nearest-rank-with-interpolation percentile, p in [0,100]. */
export function percentile(xs: number[], p: number): number | null {
  if (!xs.length) return null;
  const s = [...xs].sort((a, b) => a - b);
  const idx = (p / 100) * (s.length - 1);
  const lo = Math.floor(idx), hi = Math.ceil(idx);
  return s[lo] + (s[hi] - s[lo]) * (idx - lo);
}

export function median(xs: number[]): number | null {
  return percentile(xs, 50);
}

/** Median of a metric across results, ignoring nulls. */
export function medianOf<T>(rows: T[], f: (r: T) => number | null | undefined): number | null {
  return median(rows.map(f).filter((x): x is number => typeof x === "number" && Number.isFinite(x)));
}
