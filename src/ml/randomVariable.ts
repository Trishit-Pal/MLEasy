// Random variables: a list of values with their chances (a PMF), and a table of two variables together (a joint table).
// Tested against NumPy and scipy.stats.rv_discrete (tests/ml/randomVariable.test.ts).
// Every function returns null where the value is not defined: a PMF that is empty, has a negative chance or does not
// add up to 1; a table that is ragged, has a negative count or holds only zeros; a row with no cases.
// It never returns NaN or Infinity: a value that is not a number in the input, or a result too large or too small
// for the computer, also gives null.

import { mulberry32 } from './rng';

/** The values a random variable can take, each with its chance. */
export type Pmf = { value: number; chance: number }[];
/** Counts or chances of two random variables together: rows are the values of X, columns the values of Y. */
export type Joint = number[][];

const PMF_TOLERANCE = 1e-9; // six chances of 1/6 add up to 0.9999999999999999, not 1
const finiteOrNull = (x: number): number | null => (Number.isFinite(x) ? x : null);
const sum = (values: number[]): number => values.reduce((total, v) => total + v, 0);
/** True when all the chance lies on one value: then the spread is exactly 0, even when E[X] picks up a rounding error. */
const oneValue = (pmf: Pmf): boolean => new Set(pmf.filter((p) => p.chance > 0).map((p) => p.value)).size === 1;

function isPmf(pmf: Pmf): boolean {
  if (pmf.length === 0) return false;
  if (!pmf.every((p) => Number.isFinite(p.value) && Number.isFinite(p.chance) && p.chance >= 0)) return false;
  return Math.abs(sum(pmf.map((p) => p.chance)) - 1) <= PMF_TOLERANCE;
}

/** E[X]: the mean of the values, each weighted by its chance. */
export function expectedValue(pmf: Pmf): number | null {
  if (!isPmf(pmf)) return null;
  return finiteOrNull(sum(pmf.map((p) => p.value * p.chance)));
}

/** Var(X): the mean squared distance from E[X], each weighted by its chance (the definition, not the shortcut E[X²] − E[X]²). */
export function varianceOf(pmf: Pmf): number | null {
  const mean = expectedValue(pmf);
  if (mean === null) return null;
  if (oneValue(pmf)) return 0;
  return finiteOrNull(sum(pmf.map((p) => (p.value - mean) ** 2 * p.chance)));
}

/** The CDF at each value, F(x) = P(X ≤ x): the chances added up from the smallest value. */
export function cdfOf(pmf: Pmf): Pmf | null {
  if (!isPmf(pmf)) return null;
  const sorted = [...pmf].sort((a, b) => a.value - b.value);
  let running = 0;
  // a rounding error must not take a chance above 1, and the last step is exactly 1
  return sorted.map((p, i) => {
    running += p.chance;
    return { value: p.value, chance: i === sorted.length - 1 ? 1 : Math.min(1, running) };
  });
}

/** `count` throws (draws) from the PMF with a seeded random source: the same seed always gives the same throws. */
export function drawFrom(pmf: Pmf, count: number, seed: number): number[] | null {
  const cdf = cdfOf(pmf);
  if (cdf === null || !Number.isInteger(count) || count < 0) return null;
  const rand = mulberry32(seed);
  return Array.from({ length: count }, () => {
    const u = rand();
    // the first value whose CDF is above u; a value with chance 0 is never picked
    return (cdf.find((step) => u < step.chance) ?? cdf[cdf.length - 1]).value;
  });
}

// ---------- Two random variables: a joint table ----------

/** The table as chances that add up to 1, or null when it is ragged, has a count below 0 or not a number, or holds only zeros. */
function chancesOf(joint: Joint): Joint | null {
  const columns = joint[0]?.length ?? 0;
  if (columns === 0 || !joint.every((row) => row.length === columns && row.every((n) => Number.isFinite(n) && n >= 0))) return null;
  const total = sum(joint.map(sum));
  if (!(total > 0) || !Number.isFinite(total)) return null;
  return joint.map((row) => row.map((n) => n / total));
}

/** The chances of X alone (add each row) and of Y alone (add each column). */
export function marginals(joint: Joint): { x: number[]; y: number[] } | null {
  const p = chancesOf(joint);
  if (!p) return null;
  return { x: p.map(sum), y: p[0].map((_, j) => sum(p.map((row) => row[j]))) };
}

/** The chances of Y when X has the value of this row: the row divided by its total. Null for a row with no cases. */
export function conditionalOnX(joint: Joint, row: number): number[] | null {
  const p = chancesOf(joint);
  if (!p || !(row in p)) return null;
  const rowTotal = sum(p[row]);
  return rowTotal > 0 ? p[row].map((chance) => chance / rowTotal) : null;
}

/** X and Y are independent when every cell is the product of its two margins (up to rounding errors). */
export function isIndependent(joint: Joint, tolerance = 1e-9): boolean | null {
  const p = chancesOf(joint);
  const m = marginals(joint);
  if (!p || !m) return null;
  return p.every((row, i) => row.every((chance, j) => Math.abs(chance - m.x[i] * m.y[j]) <= tolerance));
}

/** The table with the same row and column totals in which X and Y are independent: row total × column total ÷ total. */
export function independentTable(joint: Joint): Joint | null {
  const m = marginals(joint);
  if (!m) return null;
  const total = sum(joint.map(sum));
  return m.x.map((px) => m.y.map((py) => px * py * total));
}

/** The PMF of X (or of Y) from its margin and its values; null when they do not fit. */
function marginPmf(chances: number[], values: number[]): Pmf | null {
  if (chances.length !== values.length) return null;
  return values.map((value, i) => ({ value, chance: chances[i] }));
}

/** Cov(X, Y): the mean of (X − E[X])(Y − E[Y]) over all cells, each weighted by its chance. */
export function covarianceOf(joint: Joint, xValues: number[], yValues: number[]): number | null {
  const p = chancesOf(joint);
  const m = marginals(joint);
  const px = m && marginPmf(m.x, xValues);
  const py = m && marginPmf(m.y, yValues);
  const mx = px && expectedValue(px);
  const my = py && expectedValue(py);
  if (!p || mx === null || my === null) return null;
  if (oneValue(px!) || oneValue(py!)) return 0;
  return finiteOrNull(sum(p.map((row, i) => sum(row.map((chance, j) => (xValues[i] - mx) * (yValues[j] - my) * chance)))));
}

/** ρ: the covariance divided by the two spreads, from −1 to 1. Not defined when X or Y has no spread. */
export function correlationOf(joint: Joint, xValues: number[], yValues: number[]): number | null {
  const cov = covarianceOf(joint, xValues, yValues);
  const m = marginals(joint);
  if (cov === null || !m) return null;
  // covarianceOf has checked that the values fit the table
  const varX = varianceOf(marginPmf(m.x, xValues)!);
  const varY = varianceOf(marginPmf(m.y, yValues)!);
  if (!varX || !varY) return null; // a variance of 0 would divide by 0
  const r = finiteOrNull(cov / (Math.sqrt(varX) * Math.sqrt(varY)));
  return r === null ? null : Math.min(1, Math.max(-1, r)); // a rounding error must not give 1.0000000000000002
}

/** E[Y | X = x]: the mean of Y over only the cases of this row. Null for a row with no cases. */
export function conditionalMean(joint: Joint, row: number, yValues: number[]): number | null {
  const chances = conditionalOnX(joint, row);
  const pmf = chances && marginPmf(chances, yValues);
  return pmf ? expectedValue(pmf) : null;
}
