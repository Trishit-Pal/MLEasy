// Statistical inference in pure TypeScript: normal quantiles, Student-t, chi-square and F
// distributions, MLE log-likelihoods, confidence intervals, z/t/chi2/Mann-Whitney tests,
// Benjamini-Hochberg FDR, OLS regression inference tables, bootstrap and permutation tests.
// Verified against SciPy 1.17.1 and statsmodels 0.15.0 in tests/ml/inference.test.ts.

import { quantile, spread, variance } from './describe';
import { logGamma } from './distributions';
import { average, normalPdf } from './probability';
import { mulberry32, gaussian } from './rng';

const stdNormalPdf = (z: number): number => normalPdf(z, 0, 1);
export const stdNormalCdf = (z: number): number => {
  if (z === 0) return 0.5;
  const p = 0.5 * regLowerGamma(0.5, 0.5 * z * z);
  return z > 0 ? 0.5 + p : 0.5 - p;
};

function checkPositive(x: number, name: string): void {
  if (!Number.isFinite(x) || x <= 0) {
    throw new RangeError(`${name} must be a positive finite number`);
  }
}

function checkUnitOpen(p: number, name: string): void {
  if (!Number.isFinite(p) || p <= 0 || p >= 1) {
    throw new RangeError(`${name} must lie strictly between 0 and 1`);
  }
}

function logBeta(a: number, b: number): number {
  return logGamma(a) + logGamma(b) - logGamma(a + b);
}

/**
 * Inverse standard normal CDF Phi^{-1}(p) via Acklam's rational approximation
 * followed by one Halley refinement step (~1e-15 accuracy).
 */
export function normalQuantile(p: number): number {
  checkUnitOpen(p, 'probability p');
  const a = [
    -3.969683028665376e1, 2.209460984245205e2, -2.759285104469687e2,
    1.38357751867269e2, -3.066479806614716e1, 2.506628277459239,
  ];
  const b = [
    -5.447609879822406e1, 1.615858368580409e2, -1.556989798598866e2,
    6.680131188771972e1, -1.328068155288572e1,
  ];
  const c = [
    -7.784894002430293e-3, -3.223964580411365e-1, -2.400758277161838,
    -2.549732539343734, 4.374664141464968, 2.938163982698783,
  ];
  const d = [
    7.784695709041462e-3, 3.224671290700398e-1,
    2.445134137142996, 3.754408661907416,
  ];

  const pLow = 0.02425;
  let z = 0;
  if (p < pLow) {
    const q = Math.sqrt(-2 * Math.log(p));
    z =
      (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
      ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
  } else if (p > 1 - pLow) {
    const q = Math.sqrt(-2 * Math.log(1 - p));
    z =
      -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
      ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
  } else {
    const q = p - 0.5;
    const r = q * q;
    z =
      ((((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q) /
      (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
  }

  // One Halley step against normalCdf tightens accuracy near tails.
  const err = stdNormalCdf(z) - p;
  const pdf = stdNormalPdf(z);
  if (pdf > 0) {
    const u = err / pdf;
    z = z - u / (1 + 0.5 * z * u);
  }
  return z;
}

function betaContinuedFraction(x: number, a: number, b: number): number {
  const maxIter = 200;
  const eps = 3e-15;
  const fpMin = 1e-300;
  const qab = a + b;
  const qap = a + 1;
  const qam = a - 1;
  let c = 1;
  let d = 1 - (qab * x) / qap;
  if (Math.abs(d) < fpMin) d = fpMin;
  d = 1 / d;
  let h = d;
  for (let m = 1; m <= maxIter; m++) {
    const m2 = 2 * m;
    let aa = (m * (b - m) * x) / ((qam + m2) * (a + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < fpMin) d = fpMin;
    c = 1 + aa / c;
    if (Math.abs(c) < fpMin) c = fpMin;
    d = 1 / d;
    h *= d * c;

    aa = (-(a + m) * (qab + m) * x) / ((a + m2) * (qap + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < fpMin) d = fpMin;
    c = 1 + aa / c;
    if (Math.abs(c) < fpMin) c = fpMin;
    d = 1 / d;
    const del = d * c;
    h *= del;
    if (Math.abs(del - 1) <= eps) break;
  }
  return h;
}

/** Regularized incomplete beta function I_x(a, b) for x in [0, 1], a > 0, b > 0. */
export function regIncompleteBeta(x: number, a: number, b: number): number {
  checkPositive(a, 'shape a');
  checkPositive(b, 'shape b');
  if (x <= 0) return 0;
  if (x >= 1) return 1;
  const bt = Math.exp(logGamma(a + b) - logGamma(a) - logGamma(b) + a * Math.log(x) + b * Math.log(1 - x));
  if (x < (a + 1) / (a + b + 2)) {
    return (bt * betaContinuedFraction(x, a, b)) / a;
  }
  return 1 - (bt * betaContinuedFraction(1 - x, b, a)) / b;
}

/** Regularized lower incomplete gamma function P(a, x) = gamma(a, x) / Gamma(a). */
export function regLowerGamma(a: number, x: number): number {
  checkPositive(a, 'shape a');
  if (x <= 0) return 0;
  const maxIter = 200;
  const eps = 3e-15;
  const fpMin = 1e-300;
  const lg = logGamma(a);

  if (x < a + 1) {
    let ap = a;
    let sum = 1 / a;
    let del = sum;
    for (let n = 1; n <= maxIter; n++) {
      ap += 1;
      del *= x / ap;
      sum += del;
      if (Math.abs(del) < Math.abs(sum) * eps) break;
    }
    return Math.min(1, Math.max(0, sum * Math.exp(-x + a * Math.log(x) - lg)));
  }

  let b = x + 1 - a;
  let c = 1 / fpMin;
  let d = 1 / b;
  let h = d;
  for (let i = 1; i <= maxIter; i++) {
    const an = -i * (i - a);
    b += 2;
    d = an * d + b;
    if (Math.abs(d) < fpMin) d = fpMin;
    c = b + an / c;
    if (Math.abs(c) < fpMin) c = fpMin;
    d = 1 / d;
    const del = d * c;
    h *= del;
    if (Math.abs(del - 1) <= eps) break;
  }
  const q = Math.exp(-x + a * Math.log(x) - lg) * h;
  return Math.min(1, Math.max(0, 1 - q));
}

export function studentTPdf(x: number, df: number): number {
  checkPositive(df, 'degrees of freedom');
  const coef = Math.exp(logGamma((df + 1) / 2) - logGamma(df / 2)) / Math.sqrt(df * Math.PI);
  return coef * Math.pow(1 + (x * x) / df, -(df + 1) / 2);
}

export function studentTCdf(x: number, df: number): number {
  checkPositive(df, 'degrees of freedom');
  if (x === 0) return 0.5;
  const ix = regIncompleteBeta(df / (df + x * x), df / 2, 0.5);
  return x >= 0 ? 1 - 0.5 * ix : 0.5 * ix;
}

export function studentTQuantile(p: number, df: number): number {
  checkUnitOpen(p, 'probability p');
  checkPositive(df, 'degrees of freedom');
  if (p === 0.5) return 0;
  const sign = p < 0.5 ? -1 : 1;
  const upperP = p < 0.5 ? 1 - p : p;
  let lo = 0;
  let hi = Math.max(1, Math.abs(normalQuantile(upperP)) * 2);
  while (studentTCdf(hi, df) < upperP) hi *= 2;
  for (let i = 0; i < 80; i++) {
    const mid = 0.5 * (lo + hi);
    if (studentTCdf(mid, df) < upperP) lo = mid;
    else hi = mid;
    if (hi - lo <= 1e-13 * (1 + Math.abs(mid))) break;
  }
  return sign * 0.5 * (lo + hi);
}

export function chiSquarePdf(x: number, df: number): number {
  checkPositive(df, 'degrees of freedom');
  if (x <= 0) return x === 0 && df === 2 ? 0.5 : 0;
  const k = df / 2;
  return Math.exp((k - 1) * Math.log(x) - x / 2 - k * Math.LN2 - logGamma(k));
}

export function chiSquareCdf(x: number, df: number): number {
  checkPositive(df, 'degrees of freedom');
  if (x <= 0) return 0;
  return regLowerGamma(df / 2, x / 2);
}

export function chiSquareQuantile(p: number, df: number): number {
  checkUnitOpen(p, 'probability p');
  checkPositive(df, 'degrees of freedom');
  let lo = 0;
  let hi = Math.max(df * 4, 20);
  while (chiSquareCdf(hi, df) < p) hi *= 2;
  for (let i = 0; i < 80; i++) {
    const mid = 0.5 * (lo + hi);
    if (chiSquareCdf(mid, df) < p) lo = mid;
    else hi = mid;
    if (hi - lo <= 1e-13 * (1 + Math.abs(mid))) break;
  }
  return 0.5 * (lo + hi);
}

export function fPdf(x: number, dfn: number, dfd: number): number {
  checkPositive(dfn, 'numerator df');
  checkPositive(dfd, 'denominator df');
  if (x <= 0) return 0;
  const logVal =
    (dfn / 2) * Math.log(dfn) +
    (dfd / 2) * Math.log(dfd) +
    (dfn / 2 - 1) * Math.log(x) -
    ((dfn + dfd) / 2) * Math.log(dfd + dfn * x) -
    logBeta(dfn / 2, dfd / 2);
  return Math.exp(logVal);
}

export function fCdf(x: number, dfn: number, dfd: number): number {
  checkPositive(dfn, 'numerator df');
  checkPositive(dfd, 'denominator df');
  if (x <= 0) return 0;
  return regIncompleteBeta((dfn * x) / (dfn * x + dfd), dfn / 2, dfd / 2);
}

export function bernoulliLogLikelihood(k: number, n: number, p: number): number | null {
  if (!Number.isInteger(n) || n < 1 || !Number.isInteger(k) || k < 0 || k > n) return null;
  if (!(p >= 0 && p <= 1)) return null;
  if (p === 0) return k === 0 ? 0 : null;
  if (p === 1) return k === n ? 0 : null;
  return k * Math.log(p) + (n - k) * Math.log(1 - p);
}

export function bernoulliLikelihoodCurve(
  k: number,
  n: number,
  steps = 80,
): { p: number; logLikelihood: number; likelihood: number }[] {
  const out: { p: number; logLikelihood: number; likelihood: number }[] = [];
  const pHat = k / n;
  const maxLl = bernoulliLogLikelihood(k, n, Math.min(0.9999, Math.max(0.0001, pHat))) ?? 0;
  for (let i = 1; i < steps; i++) {
    const p = i / steps;
    const ll = bernoulliLogLikelihood(k, n, p);
    if (ll !== null && Number.isFinite(ll)) {
      out.push({ p, logLikelihood: ll, likelihood: Math.exp(ll - maxLl) });
    }
  }
  return out;
}

export function bernoulliFisherInfo(n: number, pHat: number): number | null {
  if (!(n >= 1) || !(pHat > 0 && pHat < 1)) return null;
  return n / (pHat * (1 - pHat));
}

export function gaussianMle(
  values: number[],
): { muHat: number; sigmaMle: number; sUnbiased: number; logLikelihood: number } | null {
  if (values.length < 2 || !values.every(Number.isFinite)) return null;
  const muHat = average(values);
  const sigmaMle = spread(values, 'n');
  const sUnbiased = spread(values, 'n-1');
  if (muHat === null || sigmaMle === null || sUnbiased === null || sigmaMle <= 0) return null;
  const logLikelihood = gaussianLogLikelihood(values, muHat, sigmaMle);
  if (logLikelihood === null) return null;
  return { muHat, sigmaMle, sUnbiased, logLikelihood };
}

export function gaussianLogLikelihood(values: number[], mu: number, sigma: number): number | null {
  if (values.length === 0 || !Number.isFinite(mu) || !(sigma > 0) || !values.every(Number.isFinite)) return null;
  const n = values.length;
  const sq = values.reduce((sum, v) => sum + (v - mu) ** 2, 0);
  return -0.5 * n * Math.log(2 * Math.PI * sigma * sigma) - sq / (2 * sigma * sigma);
}

export function confidenceIntervalT(
  values: number[],
  confidence = 0.95,
): { mean: number; sd: number; se: number; low: number; high: number; df: number } | null {
  if (values.length < 2 || !(confidence > 0 && confidence < 1)) return null;
  const mean = average(values);
  const sd = spread(values, 'n-1');
  if (mean === null || sd === null) return null;
  const df = values.length - 1;
  const se = sd / Math.sqrt(values.length);
  const tCrit = studentTQuantile(1 - (1 - confidence) / 2, df);
  const margin = tCrit * se;
  return { mean, sd, se, low: mean - margin, high: mean + margin, df };
}

export function proportionCi(
  k: number,
  n: number,
  confidence = 0.95,
): { pHat: number; wald: [number, number]; wilson: [number, number] } | null {
  if (!Number.isInteger(n) || n < 1 || !Number.isInteger(k) || k < 0 || k > n) return null;
  const z = normalQuantile(1 - (1 - confidence) / 2);
  const pHat = k / n;
  const se = Math.sqrt((pHat * (1 - pHat)) / n);
  const wald: [number, number] = [pHat - z * se, pHat + z * se];

  const z2 = z * z;
  const denom = 1 + z2 / n;
  const center = (pHat + z2 / (2 * n)) / denom;
  const half = (z * Math.sqrt((pHat * (1 - pHat)) / n + z2 / (4 * n * n))) / denom;
  const wilson: [number, number] = [center - half, center + half];
  return { pHat, wald, wilson };
}

export type SimulatedInterval = {
  id: number;
  sampleMean: number;
  low: number;
  high: number;
  covers: boolean;
};

export function simulateConfidenceIntervals(opts: {
  mu: number;
  sigma: number;
  n: number;
  trials: number;
  confidence: number;
  seed: number;
}): { coverage: number; hitCount: number; meanWidth: number; intervals: SimulatedInterval[] } {
  const { mu, sigma, n, trials, confidence, seed } = opts;
  const rand = mulberry32(seed);
  const intervals: SimulatedInterval[] = [];
  let hits = 0;
  let widthSum = 0;
  const tCrit = studentTQuantile(1 - (1 - confidence) / 2, Math.max(1, n - 1));

  for (let i = 0; i < trials; i++) {
    const sample = Array.from({ length: n }, () => mu + sigma * gaussian(rand));
    const m = average(sample)!;
    const sd = spread(sample, 'n-1')!;
    const half = tCrit * (sd / Math.sqrt(n));
    const low = m - half;
    const high = m + half;
    const covers = low <= mu && mu <= high;
    if (covers) hits += 1;
    widthSum += 2 * half;
    intervals.push({ id: i + 1, sampleMean: m, low, high, covers });
  }
  return {
    coverage: hits / trials,
    hitCount: hits,
    meanWidth: widthSum / trials,
    intervals,
  };
}

export function zTestOneSample(opts: {
  xBar: number;
  mu0: number;
  sigma: number;
  n: number;
  alpha: number;
}): {
  se: number;
  z: number;
  pValue: number;
  zCrit: number;
  criticalBounds: [number, number];
  power: number;
} {
  const { xBar, mu0, sigma, n, alpha } = opts;
  const se = sigma / Math.sqrt(n);
  const z = (xBar - mu0) / se;
  const pValue = 2 * (1 - stdNormalCdf(Math.abs(z)));
  const zCrit = normalQuantile(1 - alpha / 2);
  const shift = Math.abs(xBar - mu0) / se;
  const power = 1 - stdNormalCdf(zCrit - shift) + stdNormalCdf(-zCrit - shift);
  return {
    se,
    z,
    pValue,
    zCrit,
    criticalBounds: [mu0 - zCrit * se, mu0 + zCrit * se],
    power,
  };
}

export function tTestOneSample(
  values: number[],
  mu0: number,
): { mean: number; sd: number; se: number; t: number; df: number; pValue: number } | null {
  if (values.length < 2) return null;
  const mean = average(values);
  const sd = spread(values, 'n-1');
  if (mean === null || sd === null || sd === 0) return null;
  const df = values.length - 1;
  const se = sd / Math.sqrt(values.length);
  const t = (mean - mu0) / se;
  const pValue = 2 * (1 - studentTCdf(Math.abs(t), df));
  return { mean, sd, se, t, df, pValue };
}

export function welchTTest(
  a: number[],
  b: number[],
): { meanA: number; meanB: number; diff: number; se: number; t: number; df: number; pValue: number } | null {
  if (a.length < 2 || b.length < 2) return null;
  const meanA = average(a);
  const meanB = average(b);
  const varA = variance(a, 'n-1');
  const varB = variance(b, 'n-1');
  if (meanA === null || meanB === null || varA === null || varB === null) return null;
  const termA = varA / a.length;
  const termB = varB / b.length;
  const seSq = termA + termB;
  if (seSq <= 0) return null;
  const se = Math.sqrt(seSq);
  const t = (meanA - meanB) / se;
  const df = (seSq * seSq) / ((termA * termA) / (a.length - 1) + (termB * termB) / (b.length - 1));
  const pValue = 2 * (1 - studentTCdf(Math.abs(t), df));
  return { meanA, meanB, diff: meanA - meanB, se, t, df, pValue };
}

export function mannWhitneyU(
  a: number[],
  b: number[],
): { uA: number; uB: number; pValue: number } | null {
  const n1 = a.length;
  const n2 = b.length;
  if (n1 < 1 || n2 < 1) return null;
  const combined = [
    ...a.map((v) => ({ v, group: 0 as const })),
    ...b.map((v) => ({ v, group: 1 as const })),
  ].sort((p, q) => p.v - q.v);

  const n = n1 + n2;
  let r1 = 0;
  let tieCorrection = 0;
  let i = 0;
  while (i < n) {
    let j = i;
    while (j + 1 < n && combined[j + 1].v === combined[i].v) j += 1;
    const avgRank = 0.5 * (i + j) + 1;
    const tieCount = j - i + 1;
    if (tieCount > 1) tieCorrection += tieCount ** 3 - tieCount;
    for (let k = i; k <= j; k++) {
      if (combined[k].group === 0) r1 += avgRank;
    }
    i = j + 1;
  }

  const uA = r1 - (n1 * (n1 + 1)) / 2;
  const uB = n1 * n2 - uA;
  const meanU = (n1 * n2) / 2;
  const sdSq = ((n1 * n2) / 12) * (n + 1 - tieCorrection / (n * (n - 1)));
  if (sdSq <= 0) return { uA, uB, pValue: 1 };
  const z = (uA - meanU) / Math.sqrt(sdSq);
  const pValue = 2 * (1 - stdNormalCdf(Math.abs(z)));
  return { uA, uB, pValue };
}

export function chiSquareContingency2x2(
  table: [[number, number], [number, number]],
): { chi2: number; df: number; pValue: number; expected: [[number, number], [number, number]] } | null {
  const r0 = table[0][0] + table[0][1];
  const r1 = table[1][0] + table[1][1];
  const c0 = table[0][0] + table[1][0];
  const c1 = table[0][1] + table[1][1];
  const total = r0 + r1;
  if (total <= 0 || r0 <= 0 || r1 <= 0 || c0 <= 0 || c1 <= 0) return null;
  const expected: [[number, number], [number, number]] = [
    [(r0 * c0) / total, (r0 * c1) / total],
    [(r1 * c0) / total, (r1 * c1) / total],
  ];
  let chi2 = 0;
  for (let r = 0; r < 2; r++) {
    for (let col = 0; col < 2; col++) {
      const obs = table[r][col];
      const exp = expected[r][col];
      chi2 += ((obs - exp) * (obs - exp)) / exp;
    }
  }
  return { chi2, df: 1, pValue: 1 - chiSquareCdf(chi2, 1), expected };
}

export function benjaminiHochberg(
  pValues: number[],
  alpha = 0.05,
): { adjusted: number[]; rejected: boolean[] } {
  const m = pValues.length;
  if (m === 0) return { adjusted: [], rejected: [] };
  const order = pValues.map((p, idx) => ({ p, idx })).sort((a, b) => a.p - b.p);
  const rawAdj = new Array<number>(m);
  for (let k = m - 1; k >= 0; k--) {
    const scaled = (order[k].p * m) / (k + 1);
    rawAdj[k] = k === m - 1 ? Math.min(1, scaled) : Math.min(rawAdj[k + 1], Math.min(1, scaled));
  }
  const adjusted = new Array<number>(m);
  for (let k = 0; k < m; k++) {
    adjusted[order[k].idx] = rawAdj[k];
  }
  return { adjusted, rejected: adjusted.map((q) => q <= alpha) };
}

export type MultipleTestRow = {
  id: number;
  rank: number;
  pValue: number;
  qValue: number;
  bhLine: number;
  bonferroniLine: number;
  isTrueEffect: boolean;
  rejectedRaw: boolean;
  rejectedBonf: boolean;
  rejectedBh: boolean;
};

export function simulateMultipleTests(opts: {
  totalTests: number;
  trueEffects: number;
  effectSizeZ: number;
  alpha: number;
  seed: number;
}): {
  rows: MultipleTestRow[];
  counts: {
    rawRejected: number;
    rawFalsePositives: number;
    bonfRejected: number;
    bonfFalsePositives: number;
    bhRejected: number;
    bhFalsePositives: number;
  };
} {
  const { totalTests, trueEffects, effectSizeZ, alpha, seed } = opts;
  const rand = mulberry32(seed);
  const pValues: number[] = [];
  const isEffect: boolean[] = [];
  for (let i = 0; i < totalTests; i++) {
    const active = i < trueEffects;
    const z = (active ? effectSizeZ : 0) + gaussian(rand);
    pValues.push(2 * (1 - stdNormalCdf(Math.abs(z))));
    isEffect.push(active);
  }
  const { adjusted, rejected } = benjaminiHochberg(pValues, alpha);
  const bonfCut = alpha / totalTests;
  const unsortRows = pValues.map((p, idx) => ({
    id: idx + 1,
    pValue: p,
    qValue: adjusted[idx],
    isTrueEffect: isEffect[idx],
    rejectedRaw: p <= alpha,
    rejectedBonf: p <= bonfCut,
    rejectedBh: rejected[idx],
  }));
  const sorted = [...unsortRows].sort((a, b) => a.pValue - b.pValue);
  const rows: MultipleTestRow[] = sorted.map((row, idx) => ({
    ...row,
    rank: idx + 1,
    bhLine: ((idx + 1) * alpha) / totalTests,
    bonferroniLine: bonfCut,
  }));

  const count = (pred: (r: MultipleTestRow) => boolean) => rows.filter(pred).length;
  return {
    rows,
    counts: {
      rawRejected: count((r) => r.rejectedRaw),
      rawFalsePositives: count((r) => r.rejectedRaw && !r.isTrueEffect),
      bonfRejected: count((r) => r.rejectedBonf),
      bonfFalsePositives: count((r) => r.rejectedBonf && !r.isTrueEffect),
      bhRejected: count((r) => r.rejectedBh),
      bhFalsePositives: count((r) => r.rejectedBh && !r.isTrueEffect),
    },
  };
}

export type OlsInferenceTable = {
  intercept: number;
  slope: number;
  seIntercept: number;
  seSlope: number;
  tIntercept: number;
  tSlope: number;
  pIntercept: number;
  pSlope: number;
  ciIntercept: [number, number];
  ciSlope: [number, number];
  rSquared: number;
  adjRSquared: number;
  fStat: number;
  fPValue: number;
  dfModel: number;
  dfResid: number;
  sigmaHat: number;
  rss: number;
  tss: number;
  residuals: number[];
};

export function fitSimpleOlsInference(
  x: number[],
  y: number[],
  confidence = 0.95,
): OlsInferenceTable | null {
  const n = x.length;
  if (n < 3 || y.length !== n) return null;
  const xBar = average(x);
  const yBar = average(y);
  if (xBar === null || yBar === null) return null;

  let sxx = 0;
  let sxy = 0;
  let tss = 0;
  for (let i = 0; i < n; i++) {
    const dx = x[i] - xBar;
    const dy = y[i] - yBar;
    sxx += dx * dx;
    sxy += dx * dy;
    tss += dy * dy;
  }
  if (sxx <= 0) return null;

  const slope = sxy / sxx;
  const intercept = yBar - slope * xBar;
  const residuals = x.map((xi, i) => y[i] - (intercept + slope * xi));
  const rss = residuals.reduce((s, r) => s + r * r, 0);
  const dfModel = 1;
  const dfResid = n - 2;
  const mse = rss / dfResid;
  const sigmaHat = Math.sqrt(mse);

  const seSlope = Math.sqrt(mse / sxx);
  const seIntercept = Math.sqrt(mse * (1 / n + (xBar * xBar) / sxx));
  const tSlope = seSlope > 0 ? slope / seSlope : 0;
  const tIntercept = seIntercept > 0 ? intercept / seIntercept : 0;
  const pSlope = seSlope > 0 ? 2 * (1 - studentTCdf(Math.abs(tSlope), dfResid)) : 1;
  const pIntercept = seIntercept > 0 ? 2 * (1 - studentTCdf(Math.abs(tIntercept), dfResid)) : 1;

  const tCrit = studentTQuantile(1 - (1 - confidence) / 2, dfResid);
  const ciIntercept: [number, number] = [intercept - tCrit * seIntercept, intercept + tCrit * seIntercept];
  const ciSlope: [number, number] = [slope - tCrit * seSlope, slope + tCrit * seSlope];

  const rSquared = tss > 0 ? 1 - rss / tss : 1;
  const adjRSquared = 1 - ((1 - rSquared) * (n - 1)) / dfResid;
  const ess = Math.max(0, tss - rss);
  const fStat = mse > 0 ? ess / mse : 0;
  const fPValue = 1 - fCdf(fStat, dfModel, dfResid);

  return {
    intercept,
    slope,
    seIntercept,
    seSlope,
    tIntercept,
    tSlope,
    pIntercept,
    pSlope,
    ciIntercept,
    ciSlope,
    rSquared,
    adjRSquared,
    fStat,
    fPValue,
    dfModel,
    dfResid,
    sigmaHat,
    rss,
    tss,
    residuals,
  };
}

export function regressionBands(
  x: number[],
  y: number[],
  xGrid: number[],
  confidence = 0.95,
): { x: number; yHat: number; ciLow: number; ciHigh: number; piLow: number; piHigh: number }[] | null {
  const fit = fitSimpleOlsInference(x, y, confidence);
  if (!fit) return null;
  const n = x.length;
  const xBar = average(x)!;
  const sxx = x.reduce((s, xi) => s + (xi - xBar) ** 2, 0);
  const tCrit = studentTQuantile(1 - (1 - confidence) / 2, fit.dfResid);
  return xGrid.map((xg) => {
    const yHat = fit.intercept + fit.slope * xg;
    const lev = 1 / n + ((xg - xBar) ** 2) / sxx;
    const ciHalf = tCrit * fit.sigmaHat * Math.sqrt(lev);
    const piHalf = tCrit * fit.sigmaHat * Math.sqrt(1 + lev);
    return {
      x: xg,
      yHat,
      ciLow: yHat - ciHalf,
      ciHigh: yHat + ciHalf,
      piLow: yHat - piHalf,
      piHigh: yHat + piHalf,
    };
  });
}

export function bootstrapStatistic(
  values: number[],
  stat: 'mean' | 'median',
  replicates: number,
  seed: number,
  confidence = 0.95,
): { observed: number; samples: number[]; se: number; ciLow: number; ciHigh: number } | null {
  const n = values.length;
  if (n < 2 || replicates < 20) return null;
  const evalStat = (arr: number[]) => (stat === 'mean' ? average(arr)! : quantile(arr, 0.5)!);
  const observed = evalStat(values);
  const rand = mulberry32(seed);
  const samples: number[] = [];
  const buf = new Array<number>(n);
  for (let b = 0; b < replicates; b++) {
    for (let i = 0; i < n; i++) {
      buf[i] = values[Math.floor(rand() * n)];
    }
    samples.push(evalStat(buf));
  }
  const se = spread(samples, 'n-1')!;
  const alpha = (1 - confidence) / 2;
  const ciLow = quantile(samples, alpha)!;
  const ciHigh = quantile(samples, 1 - alpha)!;
  return { observed, samples, se, ciLow, ciHigh };
}

export function permutationTestDiff(
  a: number[],
  b: number[],
  replicates: number,
  seed: number,
): { observedDiff: number; nullDiffs: number[]; pValue: number } | null {
  if (a.length < 1 || b.length < 1 || replicates < 20) return null;
  const observedDiff = average(a)! - average(b)!;
  const pooled = [...a, ...b];
  const nTotal = pooled.length;
  const nA = a.length;
  const rand = mulberry32(seed);
  const nullDiffs: number[] = [];
  let extremeCount = 0;
  const absObs = Math.abs(observedDiff) - 1e-12;

  for (let r = 0; r < replicates; r++) {
    const work = [...pooled];
    for (let i = nTotal - 1; i > 0; i--) {
      const j = Math.floor(rand() * (i + 1));
      const tmp = work[i];
      work[i] = work[j];
      work[j] = tmp;
    }
    let sumA = 0;
    let sumB = 0;
    for (let i = 0; i < nA; i++) sumA += work[i];
    for (let i = nA; i < nTotal; i++) sumB += work[i];
    const diff = sumA / nA - sumB / (nTotal - nA);
    nullDiffs.push(diff);
    if (Math.abs(diff) >= absObs) extremeCount += 1;
  }

  return {
    observedDiff,
    nullDiffs,
    pValue: (extremeCount + 1) / (replicates + 1),
  };
}

/** Exact two-sided permutation test for two small independent samples (nTotal <= 20). */
export function exactPermutationTwoSample(
  a: number[],
  b: number[],
): { observedDiff: number; totalSplits: number; pValue: number } | null {
  const nA = a.length;
  const nB = b.length;
  const nTotal = nA + nB;
  if (nA < 1 || nB < 1 || nTotal > 20) return null;
  const pooled = [...a, ...b];
  const totalSum = pooled.reduce((s, v) => s + v, 0);
  const observedDiff = average(a)! - average(b)!;
  const absObs = Math.abs(observedDiff) - 1e-12;

  let totalSplits = 0;
  let extreme = 0;

  function pick(start: number, picked: number, sumA: number): void {
    if (picked === nA) {
      const meanA = sumA / nA;
      const meanB = (totalSum - sumA) / nB;
      totalSplits += 1;
      if (Math.abs(meanA - meanB) >= absObs) extreme += 1;
      return;
    }
    const maxStart = nTotal - (nA - picked);
    for (let i = start; i <= maxStart; i++) {
      pick(i + 1, picked + 1, sumA + pooled[i]);
    }
  }

  pick(0, 0, 0);
  return { observedDiff, totalSplits, pValue: extreme / totalSplits };
}
