// Numbers that describe a list of values: the middle, the spread, quartiles, outliers and skewness,
// and how two lists move together. Tested against NumPy, SciPy and pandas (tests/ml/describe.test.ts).
// Every function returns null where the value is not defined (modes and outliers return an empty list).
// It never returns NaN or Infinity: a value that is not a number in the input, or a result too large or too small
// for the computer, also gives null.

import { average } from './probability';

export type DivideBy = 'n' | 'n-1';
export type Quartiles = { q1: number; q2: number; q3: number; iqr: number };

const sortedCopy = (values: number[]): number[] => [...values].sort((a, b) => a - b);
const allEqual = (values: number[]): boolean => values.every((v) => v === values[0]);
const allFinite = (values: number[]): boolean => values.every(Number.isFinite);
const finiteOrNull = (x: number): number | null => (Number.isFinite(x) ? x : null);

/**
 * The value below which a share q of the values lies (q from 0 to 1), with straight-line interpolation:
 * the position q · (n − 1) in the sorted list, counted from 0. The same as NumPy's method "linear" and pandas .quantile().
 */
export function quantile(values: number[], q: number): number | null {
  if (values.length === 0 || !allFinite(values) || !(q >= 0 && q <= 1)) return null;
  const sorted = sortedCopy(values);
  const position = q * (sorted.length - 1);
  const below = Math.floor(position);
  const above = Math.min(below + 1, sorted.length - 1);
  return finiteOrNull(sorted[below] + (position - below) * (sorted[above] - sorted[below]));
}

/** The middle value of the sorted list; for an even count, halfway between the two middle values. */
export const median = (values: number[]): number | null => quantile(values, 0.5);

/** The values that appear most often, smallest first. If every value appears once, every value is a mode (as pandas .mode()). */
export function modes(values: number[]): number[] {
  if (!allFinite(values)) return [];
  const counts = new Map<number, number>();
  for (const v of values) counts.set(v, (counts.get(v) ?? 0) + 1);
  const most = Math.max(0, ...counts.values());
  return sortedCopy([...counts.keys()].filter((v) => counts.get(v) === most));
}

export function quartiles(values: number[]): Quartiles | null {
  const [q1, q2, q3] = [0.25, 0.5, 0.75].map((q) => quantile(values, q));
  if (q1 === null || q2 === null || q3 === null) return null;
  const iqr = finiteOrNull(q3 - q1);
  return iqr === null ? null : { q1, q2, q3, iqr };
}

/** The average squared distance from the mean, dividing by n (a whole population) or by n − 1 (a sample). */
export function variance(values: number[], divideBy: DivideBy): number | null {
  const n = values.length;
  const divisor = divideBy === 'n' ? n : n - 1;
  if (n === 0 || divisor <= 0 || !allFinite(values)) return null;
  // equal values have a spread of exactly 0, even when the mean picks up a rounding error ((0.1 + 0.1 + 0.1) / 3)
  if (allEqual(values)) return 0;
  const centre = average(values)!;
  return finiteOrNull(values.reduce((sum, v) => sum + (v - centre) * (v - centre), 0) / divisor);
}

/** The spread (standard deviation): the square root of the variance. */
export function spread(values: number[], divideBy: DivideBy): number | null {
  const v = variance(values, divideBy);
  return v === null ? null : Math.sqrt(v);
}

/** The fences of the 1.5 × IQR rule: 1.5 IQR below the first quartile and above the third. */
export function fences(values: number[]): { low: number; high: number } | null {
  const q = quartiles(values);
  if (!q) return null;
  const low = finiteOrNull(q.q1 - 1.5 * q.iqr);
  const high = finiteOrNull(q.q3 + 1.5 * q.iqr);
  return low === null || high === null ? null : { low, high };
}

/**
 * The values outside the fences, in their order. When the IQR is 0 (every value from the place of Q1 to the place
 * of Q3 is equal), the rule would call every value that is not on that one value an outlier, which says little;
 * then no value is flagged.
 */
export function outliers(values: number[]): number[] {
  const q = quartiles(values);
  const f = fences(values);
  if (!q || !f || q.iqr === 0) return [];
  return values.filter((v) => v < f.low || v > f.high);
}

/** The mean of the cubed z-scores, with the spread that divides by n (as scipy.stats.skew). Not defined when the spread is 0. */
export function skewness(values: number[]): number | null {
  const sd = spread(values, 'n');
  if (sd === null || sd === 0) return null;
  const centre = average(values)!;
  return finiteOrNull(values.reduce((sum, v) => sum + ((v - centre) / sd) ** 3, 0) / values.length);
}

/** How two lists rise and fall together: the average product of their distances from their means, dividing by n − 1. */
export function covariance(xs: number[], ys: number[]): number | null {
  const n = xs.length;
  if (n < 2 || ys.length !== n || !allFinite(xs) || !allFinite(ys)) return null;
  if (allEqual(xs) || allEqual(ys)) return 0;
  const mx = average(xs)!;
  const my = average(ys)!;
  return finiteOrNull(xs.reduce((sum, x, i) => sum + (x - mx) * (ys[i] - my), 0) / (n - 1));
}

/** The covariance on a common scale, from −1 to 1. Not defined when one list has no spread. */
export function correlation(xs: number[], ys: number[]): number | null {
  const cov = covariance(xs, ys);
  const sx = spread(xs, 'n-1');
  const sy = spread(ys, 'n-1');
  if (cov === null || sx === null || sy === null || allEqual(xs) || allEqual(ys)) return null;
  // tiny values can make a spread 0 or the covariance 0 by underflow: 0 / 0 is not a number
  const r = finiteOrNull(cov / (sx * sy));
  return r === null ? null : Math.min(1, Math.max(-1, r)); // a rounding error must not give 1.0000000000000002
}
