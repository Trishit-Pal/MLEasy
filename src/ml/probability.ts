// Chance: throwing coins and dice, averages and spread, and the bell curve (normal distribution).
// The bell curve functions are tested against SciPy (tests/playgrounds/probabilityState.test.ts).

import { gaussian, mulberry32 } from './rng';

// ---------- Throwing coins and dice ----------

/** n throws with a seeded random source. A coin gives 0 (tails) or 1 (heads). A die gives 1 to 6. */
export function simulate(kind: 'coin' | 'die', n: number, seed: number): number[] {
  const rand = mulberry32(seed);
  return Array.from({ length: n }, () => (kind === 'coin' ? (rand() < 0.5 ? 1 : 0) : 1 + Math.floor(rand() * 6)));
}

// ---------- Average and spread ----------

/** The average (mean). Null when there are no values. */
export function average(values: number[]): number | null {
  if (values.length === 0) return null;
  return values.reduce((sum, v) => sum + v, 0) / values.length;
}

/** The spread (standard deviation): the typical distance of the values from their average. */
export function standardDeviation(values: number[]): number | null {
  const mean = average(values);
  if (mean === null) return null;
  return Math.sqrt(values.reduce((sum, v) => sum + (v - mean) ** 2, 0) / values.length);
}

// ---------- The bell curve ----------

/** The height of the bell curve at x. */
export function normalPdf(x: number, mean: number, sd: number): number {
  const z = (x - mean) / sd;
  return Math.exp(-0.5 * z * z) / (sd * Math.sqrt(2 * Math.PI));
}

/** The "error function", by a well-known approximation that is right to about 7 decimal places. */
function erf(x: number): number {
  const sign = x < 0 ? -1 : 1;
  const t = 1 / (1 + 0.3275911 * Math.abs(x));
  const poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
  return sign * (1 - poly * Math.exp(-x * x));
}

/** The area under the bell curve to the left of x: the chance of a value below x. */
export function normalCdf(x: number, mean: number, sd: number): number {
  return 0.5 * (1 + erf((x - mean) / (sd * Math.SQRT2)));
}

/** The chance of a value between a and b (given in either order). */
export function probabilityBetween(a: number, b: number, mean: number, sd: number): number {
  const low = Math.min(a, b);
  const high = Math.max(a, b);
  return Math.max(0, normalCdf(high, mean, sd) - normalCdf(low, mean, sd));
}

/** n random values that follow a bell curve with this mean and spread. */
export function sampleNormal(n: number, mean: number, sd: number, seed: number): number[] {
  const rand = mulberry32(seed);
  return Array.from({ length: n }, () => mean + sd * gaussian(rand));
}

export type Bin = {
  /** the middle of the bin */
  x: number;
  count: number;
  /** share of all values in this bin, divided by the bin width, so it can be compared with the bell curve */
  density: number;
};

/** Sorts values into bins of equal width between range[0] and range[1]. Values outside are left out. */
export function histogram(values: number[], binWidth: number, range: [number, number]): Bin[] {
  const binCount = Math.round((range[1] - range[0]) / binWidth);
  const counts = new Array<number>(binCount).fill(0);
  for (const value of values) {
    const index = Math.floor((value - range[0]) / binWidth);
    if (index >= 0 && index < binCount) counts[index]++;
  }
  return counts.map((count, i) => ({
    x: range[0] + (i + 0.5) * binWidth,
    count,
    density: values.length === 0 ? 0 : count / (values.length * binWidth),
  }));
}
