// Chances for the common distributions. This file holds the discrete ones (Bernoulli, binomial, geometric, Poisson)
// and the counting rules they need. Tested against math.perm, math.comb, math.lgamma and scipy.stats
// (tests/ml/distributions.test.ts).
//
// A chance that is asked for a value that cannot happen (a k below 0, above n, or with decimals) is 0.
// A setting that is out of range (p above 1, n below 1 or with decimals, a negative rate) throws a RangeError:
// the playground keeps its sliders inside the ranges, so this only shows a mistake in the code.
// Every chance is worked out through logarithms, so n = 100 does not overflow. Nothing here returns NaN.
// choose and arrangements work with the numbers themselves and give Infinity when the result is too big for the
// computer (more than about 170! for arrangements); the chances never call them.

// The coefficients of Lanczos' approximation of the gamma function (g = 7, 9 terms), good to about 15 digits.
const LANCZOS = [
  0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905,
  -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7,
];
const LANCZOS_G = 7;

/** ln of the gamma function: ln Γ(x), which for a whole number is ln((x − 1)!). Needs x above 0. */
export function logGamma(x: number): number {
  if (!Number.isFinite(x) || x <= 0) throw new RangeError('logGamma needs a finite number above 0');
  // below 0.5 the formula loses digits: the reflection rule Γ(x) Γ(1 − x) = π / sin(πx) turns x into 1 − x
  if (x < 0.5) return Math.log(Math.PI / Math.sin(Math.PI * x)) - logGamma(1 - x);
  const z = x - 1;
  const t = z + LANCZOS_G + 0.5;
  let series = LANCZOS[0];
  for (let i = 1; i < LANCZOS.length; i++) series += LANCZOS[i] / (z + i);
  return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(series);
}

const isWhole = (x: number): boolean => Number.isInteger(x);

/** "n choose k": the ways to pick k things out of n when the order does not matter. 0 when k is below 0 or above n. */
export function choose(n: number, k: number): number {
  if (!isWhole(n) || !isWhole(k) || n < 0 || k < 0 || k > n) return 0;
  const small = Math.min(k, n - k); // n choose k = n choose (n − k): fewer steps
  let ways = 1;
  // after step i the value is exactly (n − small + i) choose i, so it is a whole number at every step
  for (let i = 1; i <= small; i++) ways = (ways * (n - small + i)) / i;
  return ways < 2 ** 53 ? Math.round(ways) : ways;
}

/** The ways to pick k things out of n and put them in order: n × (n − 1) × … × (n − k + 1), which is n!/(n − k)!. */
export function arrangements(n: number, k: number): number {
  if (!isWhole(n) || !isWhole(k) || n < 0 || k < 0 || k > n) return 0;
  let ways = 1;
  for (let i = 0; i < k; i++) ways *= n - i;
  return ways;
}

const logChoose = (n: number, k: number): number => logGamma(n + 1) - logGamma(k + 1) - logGamma(n - k + 1);

function checkChance(p: number, lowest: number): void {
  if (!Number.isFinite(p) || p < lowest || p > 1) throw new RangeError(`the chance p must lie from ${lowest} to 1`);
}
function checkTries(n: number): void {
  if (!isWhole(n) || n < 1) throw new RangeError('the number of tries n must be a whole number from 1');
}
function checkRate(rate: number): void {
  if (!Number.isFinite(rate) || rate < 0) throw new RangeError('the rate must be a number from 0');
}

/** P(X = k) for the number of successes in n independent tries with the same chance p. */
export function binomialPmf(k: number, n: number, p: number): number {
  checkTries(n);
  checkChance(p, 0);
  if (!isWhole(k) || k < 0 || k > n) return 0;
  // ln 0 is not a number: the two certain cases are written out
  if (p === 0) return k === 0 ? 1 : 0;
  if (p === 1) return k === n ? 1 : 0;
  return Math.exp(logChoose(n, k) + k * Math.log(p) + (n - k) * Math.log1p(-p));
}

/** P(X = k) for the try on which the first success comes: k = 1, 2, 3, … (a count that starts at 1, as scipy.stats.geom does). */
export function geometricPmf(k: number, p: number): number {
  checkChance(p, Number.MIN_VALUE);
  if (!isWhole(k) || k < 1) return 0;
  return Math.pow(1 - p, k - 1) * p;
}

/** P(X = k) for the number of events in one interval when they come at a steady average rate. */
export function poissonPmf(k: number, rate: number): number {
  checkRate(rate);
  if (!isWhole(k) || k < 0) return 0;
  if (rate === 0) return k === 0 ? 1 : 0;
  return Math.exp(-rate + k * Math.log(rate) - logGamma(k + 1));
}

export type Discrete =
  | { kind: 'bernoulli'; p: number }
  | { kind: 'binomial'; n: number; p: number }
  | { kind: 'geometric'; p: number }
  | { kind: 'poisson'; rate: number };

/** The bars of the chart: the value k and its chance. */
export type Bar = { k: number; chance: number };

function check(d: Discrete): void {
  switch (d.kind) {
    case 'bernoulli':
      return checkChance(d.p, 0);
    case 'binomial':
      checkTries(d.n);
      return checkChance(d.p, 0);
    case 'geometric':
      return checkChance(d.p, Number.MIN_VALUE);
    case 'poisson':
      return checkRate(d.rate);
  }
}

/** The smallest value that can happen: 1 for the geometric (the first try), 0 for the others. */
export function firstValue(d: Discrete): number {
  return d.kind === 'geometric' ? 1 : 0;
}

/** The largest value that can happen, or null when the values go on without end. */
function lastValue(d: Discrete): number | null {
  if (d.kind === 'bernoulli') return 1;
  if (d.kind === 'binomial') return d.n;
  return null;
}

function pmfOf(d: Discrete, k: number): number {
  switch (d.kind) {
    case 'bernoulli':
      return binomialPmf(k, 1, d.p);
    case 'binomial':
      return binomialPmf(k, d.n, d.p);
    case 'geometric':
      return geometricPmf(k, d.p);
    case 'poisson':
      return poissonPmf(k, d.rate);
  }
}

/** The chance of every value above k, where it is known exactly without adding up (the geometric), and null where it is not. */
function exactTail(d: Discrete, k: number): number | null {
  return d.kind === 'geometric' ? Math.pow(1 - d.p, k) : null;
}

/** The bars stop at the first value after which the chance left over is below this. */
const LEFT_OVER = 1e-6;
const MOST_BARS = 5000; // far above the 1,400 bars the smallest geometric chance (0.01) needs

/**
 * The bars of a distribution, from its first value up to the first value after which the chance left over is below
 * 0.000001. `cutOff` is that chance left over: the share of the chance that is beyond the last bar and not drawn.
 * It is exactly 0 when the last bar is the last value that can happen. The bars plus `cutOff` add up to 1.
 */
export function pmfBars(d: Discrete): { bars: Bar[]; cutOff: number } {
  check(d);
  const last = lastValue(d);
  const bars: Bar[] = [];
  let total = 0;
  for (let k = firstValue(d); bars.length < MOST_BARS; k++) {
    const chance = pmfOf(d, k);
    bars.push({ k, chance });
    total += chance;
    if (last !== null && k >= last) return { bars, cutOff: 0 };
    const leftOver = exactTail(d, k) ?? Math.max(0, 1 - total);
    if (leftOver < LEFT_OVER) return { bars, cutOff: leftOver };
  }
  return { bars, cutOff: Math.max(0, 1 - total) };
}

/** The mean (the long-run average) of the distribution. */
export function meanOf(d: Discrete): number {
  check(d);
  switch (d.kind) {
    case 'bernoulli':
      return d.p;
    case 'binomial':
      return d.n * d.p;
    case 'geometric':
      return 1 / d.p;
    case 'poisson':
      return d.rate;
  }
}

/** The variance of the distribution. */
export function varianceOfDistribution(d: Discrete): number {
  check(d);
  switch (d.kind) {
    case 'bernoulli':
      return d.p * (1 - d.p);
    case 'binomial':
      return d.n * d.p * (1 - d.p);
    case 'geometric':
      return (1 - d.p) / (d.p * d.p);
    case 'poisson':
      return d.rate;
  }
}

/**
 * P(X ≤ k): the bars added up from the first value to k (a k with decimals counts as the whole number below it).
 * 0 below the first value. 1 beyond the last bar: for a Poisson, a geometric or a binomial that stops early,
 * the chance left over is below 0.000001 there.
 */
export function chanceAtMost(d: Discrete, k: number): number {
  check(d);
  if (Number.isNaN(k)) throw new RangeError('k must be a number');
  const whole = Math.floor(k);
  const first = firstValue(d);
  if (whole < first) return 0;
  const { bars, cutOff } = pmfBars(d);
  const lastBar = bars[bars.length - 1].k;
  if (whole > lastBar || (whole === lastBar && cutOff === 0)) return 1;
  let total = 0;
  for (let i = 0; i <= whole - first; i++) total += bars[i].chance;
  return Math.min(1, total);
}
