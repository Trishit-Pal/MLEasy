// Information theory (entropy, KL divergence, mutual information, maximum entropy),
// time-series foundations (AR(1), trend, seasonal, random walk, ACF, chronological split & baselines),
// and 1D variational inference (bimodal target posterior, Gaussian q, reverse/forward KL, ELBO).
// Verified against NumPy, SciPy, statsmodels and scikit-learn in tests/ml/advanced.test.ts.

import { gaussian, mulberry32 } from './rng';

export const VARIATIONAL_LOG_Z = Math.log(2.4);
export const MODE_SEEKING_OPT = { mu: 2.0, sigma: 0.55 } as const;
export const MASS_COVERING_OPT = { mu: 0.39, sigma: 2.36 } as const;

const GRID_MIN = -5;
const GRID_MAX = 5;
const GRID_STEPS = 401;
const GRID_DZ = (GRID_MAX - GRID_MIN) / (GRID_STEPS - 1);
const VI_MODES: readonly { weight: number; mean: number; std: number }[] = [
  { weight: 0.4, mean: -2.2, std: 0.5 },
  { weight: 0.6, mean: 2.0, std: 0.55 },
];

export type MiDatasetKind = 'linear' | 'u-curve' | 'independent';
export type TimeSeriesKind = 'ar1' | 'trend' | 'seasonal' | 'random-walk';

function normalDensityPoint(x: number, mu: number, sigma: number): number {
  const z = (x - mu) / sigma;
  return Math.exp(-0.5 * z * z) / (sigma * Math.sqrt(2 * Math.PI));
}

function normalizePositive(weights: readonly number[]): number[] {
  const sum = weights.reduce((acc, w) => acc + (w > 0 ? w : 0), 0);
  if (!(sum > 0)) return weights.map(() => 1 / weights.length);
  return weights.map((w) => (w > 0 ? w / sum : 0));
}

/** Shannon entropy H(P) = -sum p_i log_b(p_i) (ignoring zero-probability bins). */
export function shannonEntropy(probs: readonly number[], base = 2): number {
  if (!(base > 0) || base === 1) return Number.NaN;
  const p = normalizePositive(probs);
  const denom = Math.log(base);
  let total = 0;
  for (const pi of p) {
    if (pi > 0) total -= (pi * Math.log(pi)) / denom;
  }
  return total;
}

/** KL divergence D_KL(P || Q) = sum p_i log_b(p_i / q_i). Returns NaN when P places mass where Q = 0. */
export function klDivergence(pRaw: readonly number[], qRaw: readonly number[], base = 2): number {
  if (pRaw.length !== qRaw.length || pRaw.length === 0 || !(base > 0) || base === 1) return Number.NaN;
  const p = normalizePositive(pRaw);
  const q = normalizePositive(qRaw);
  const denom = Math.log(base);
  let total = 0;
  for (let i = 0; i < p.length; i++) {
    const pi = p[i];
    const qi = q[i];
    if (pi > 0) {
      if (!(qi > 0)) return Number.NaN;
      total += (pi * Math.log(pi / qi)) / denom;
    }
  }
  return total;
}

/** Uniform distribution maximizing discrete Shannon entropy over k outcomes. */
export function maxEntropyUniform(k: number): number[] {
  if (k < 1) throw new RangeError('k must be at least 1');
  return Array.from({ length: k }, () => 1 / k);
}

/**
 * Constrained maximum-entropy distribution over outcomes [0, 1, ..., k-1] matching targetMean.
 * Uses strictly monotone exponential tilting and bisection.
 */
export function maxEntropyWithMean(k: number, targetMean: number, tol = 1e-12): number[] {
  if (k < 2) return [1];
  const minMean = 0;
  const maxMean = k - 1;
  const clamped = Math.max(minMean + 1e-6, Math.min(maxMean - 1e-6, targetMean));

  const weightsAt = (lambda: number): number[] => {
    const raw: number[] = [];
    for (let i = 0; i < k; i++) raw.push(Math.exp(lambda * i));
    return normalizePositive(raw);
  };
  const meanOf = (p: readonly number[]): number => p.reduce((acc, pi, i) => acc + i * pi, 0);

  let lo = -30;
  let hi = 30;
  for (let iter = 0; iter < 80; iter++) {
    const mid = 0.5 * (lo + hi);
    const m = meanOf(weightsAt(mid));
    if (Math.abs(m - clamped) < tol) return weightsAt(mid);
    if (m < clamped) lo = mid;
    else hi = mid;
  }
  return weightsAt(0.5 * (lo + hi));
}

/** Exact mutual information I(X; Y) from a 2D contingency / joint count or probability table. */
export function mutualInformationFromJoint(joint: readonly (readonly number[])[], base = 2): number {
  if (joint.length === 0 || !(base > 0) || base === 1) return Number.NaN;
  const cols = joint[0]?.length ?? 0;
  if (cols === 0) return Number.NaN;

  let grandTotal = 0;
  const rowSums = new Array<number>(joint.length).fill(0);
  const colSums = new Array<number>(cols).fill(0);
  for (let r = 0; r < joint.length; r++) {
    const row = joint[r];
    if (!row || row.length !== cols) return Number.NaN;
    for (let c = 0; c < cols; c++) {
      const v = row[c];
      if (v > 0) {
        grandTotal += v;
        rowSums[r] += v;
        colSums[c] += v;
      }
    }
  }
  if (!(grandTotal > 0)) return 0;

  const denom = Math.log(base);
  let mi = 0;
  for (let r = 0; r < joint.length; r++) {
    const px = rowSums[r] / grandTotal;
    if (!(px > 0)) continue;
    const row = joint[r];
    if (!row) continue;
    for (let c = 0; c < cols; c++) {
      const pxy = row[c] / grandTotal;
      const py = colSums[c] / grandTotal;
      if (pxy > 0 && py > 0) {
        mi += (pxy * Math.log(pxy / (px * py))) / denom;
      }
    }
  }
  return Math.max(0, mi);
}

/** Sample Pearson correlation coefficient r. */
export function pearsonR(xs: readonly number[], ys: readonly number[]): number {
  if (xs.length !== ys.length || xs.length < 2) return Number.NaN;
  const n = xs.length;
  let sx = 0;
  let sy = 0;
  for (let i = 0; i < n; i++) {
    sx += xs[i];
    sy += ys[i];
  }
  const mx = sx / n;
  const my = sy / n;
  let num = 0;
  let vx = 0;
  let vy = 0;
  for (let i = 0; i < n; i++) {
    const dx = xs[i] - mx;
    const dy = ys[i] - my;
    num += dx * dy;
    vx += dx * dx;
    vy += dy * dy;
  }
  const denom = Math.sqrt(vx * vy);
  return denom <= 1e-12 ? Number.NaN : num / denom;
}

/** Equal-width histogram-binned Mutual Information matching numpy.histogram2d + mutual_info_score. */
export function binnedMutualInformation(xs: readonly number[], ys: readonly number[], bins = 6, base = 2): number {
  if (xs.length !== ys.length || xs.length === 0 || bins < 2) return Number.NaN;
  let minX = xs[0];
  let maxX = xs[0];
  let minY = ys[0];
  let maxY = ys[0];
  for (let i = 1; i < xs.length; i++) {
    if (xs[i] < minX) minX = xs[i];
    if (xs[i] > maxX) maxX = xs[i];
    if (ys[i] < minY) minY = ys[i];
    if (ys[i] > maxY) maxY = ys[i];
  }
  const spanX = maxX - minX;
  const spanY = maxY - minY;
  if (!(spanX > 1e-12) || !(spanY > 1e-12)) return 0;

  const counts = Array.from({ length: bins }, () => new Array<number>(bins).fill(0));
  for (let i = 0; i < xs.length; i++) {
    const bx = Math.min(bins - 1, Math.max(0, Math.floor(((xs[i] - minX) / spanX) * bins)));
    const by = Math.min(bins - 1, Math.max(0, Math.floor(((ys[i] - minY) / spanY) * bins)));
    counts[bx][by] += 1;
  }
  return mutualInformationFromJoint(counts, base);
}

/** Deterministic 2D dataset highlighting where correlation misses curved dependence. */
export function generateMiDataset(kind: MiDatasetKind, noise: number, n = 120, seed = 42): { xs: number[]; ys: number[] } {
  const rand = mulberry32(seed);
  const xs: number[] = [];
  const ys: number[] = [];
  for (let i = 0; i < n; i++) {
    const x = -1 + (2 * i) / (n - 1);
    const eps = gaussian(rand);
    let y = 0;
    if (kind === 'linear') y = 0.9 * x + noise * eps;
    else if (kind === 'u-curve') y = 1.6 * x * x - 0.6 + noise * eps;
    else y = (0.35 + noise) * eps;
    xs.push(x);
    ys.push(y);
  }
  return { xs, ys };
}

/** Generates deterministic synthetic series for stationarity, ACF, and forecasting baselines. */
export function generateTimeSeries(
  kind: TimeSeriesKind,
  n: number,
  phi: number,
  trendSlope = 0.08,
  seed = 17,
): number[] {
  const rand = mulberry32(seed);
  const out = new Array<number>(n).fill(0);
  if (n === 0) return out;
  const eps0 = gaussian(rand);
  out[0] = kind === 'random-walk' ? 0 : eps0 * 0.6;
  let state = out[0];

  for (let t = 1; t < n; t++) {
    const eps = gaussian(rand) * 0.55;
    if (kind === 'ar1') {
      state = phi * state + eps;
      out[t] = state;
    } else if (kind === 'trend') {
      state = 0.35 * state + eps;
      out[t] = trendSlope * t + state;
    } else if (kind === 'seasonal') {
      out[t] = 1.75 * Math.sin((2 * Math.PI * t) / 12) + 0.35 * eps;
    } else {
      state += eps;
      out[t] = state;
    }
  }
  return out;
}

/**
 * Sample autocorrelation for lags 1..maxLag matching statsmodels.tsa.stattools.acf(..., fft=False)[1:].
 */
export function sampleAutocorrelation(series: readonly number[], maxLag: number): number[] {
  const n = series.length;
  if (n < 2 || maxLag < 1) return [];
  const mean = series.reduce((a, b) => a + b, 0) / n;
  let denom = 0;
  for (let t = 0; t < n; t++) {
    const d = series[t] - mean;
    denom += d * d;
  }
  if (!(denom > 1e-12)) return Array.from({ length: maxLag }, () => 0);

  const acf: number[] = [];
  for (let lag = 1; lag <= maxLag; lag++) {
    if (lag >= n) {
      acf.push(0);
      continue;
    }
    let num = 0;
    for (let t = lag; t < n; t++) {
      num += (series[t] - mean) * (series[t - lag] - mean);
    }
    acf.push(num / denom);
  }
  return acf;
}

export function chronologicalSplit(series: readonly number[], testCount: number): { train: number[]; test: number[] } {
  const split = Math.max(1, Math.min(series.length - 1, series.length - testCount));
  return {
    train: series.slice(0, split),
    test: series.slice(split),
  };
}

export function naiveForecast(train: readonly number[], horizon: number): number[] {
  if (train.length === 0 || horizon <= 0) return [];
  const last = train[train.length - 1];
  return Array.from({ length: horizon }, () => last);
}

export function movingAverageForecast(train: readonly number[], window: number, horizon: number): number[] {
  if (train.length === 0 || horizon <= 0) return [];
  const w = Math.max(1, Math.min(train.length, Math.round(window)));
  let sum = 0;
  for (let i = train.length - w; i < train.length; i++) sum += train[i];
  const avg = sum / w;
  return Array.from({ length: horizon }, () => avg);
}

export function forecastMae(actual: readonly number[], pred: readonly number[]): number {
  const m = Math.min(actual.length, pred.length);
  if (m === 0) return Number.NaN;
  let sum = 0;
  for (let i = 0; i < m; i++) sum += Math.abs(actual[i] - pred[i]);
  return sum / m;
}

/** 1D bimodal posterior grid over z in [-5, 5] for variational inference visualization. */
export function targetPosteriorGrid(): { z: number[]; density: number[]; mass: number[]; dz: number } {
  const z: number[] = [];
  const density: number[] = [];
  for (let i = 0; i < GRID_STEPS; i++) {
    const zi = GRID_MIN + i * GRID_DZ;
    z.push(zi);
    let d = 0;
    for (const mode of VI_MODES) {
      d += mode.weight * normalDensityPoint(zi, mode.mean, mode.std);
    }
    density.push(d);
  }
  const mass = normalizePositive(density);
  return { z, density, mass, dz: GRID_DZ };
}

export function gaussianOnGrid(z: readonly number[], mu: number, sigma: number): { density: number[]; mass: number[] } {
  const safeSigma = Math.max(0.05, sigma);
  const density = z.map((zi) => normalDensityPoint(zi, mu, safeSigma));
  const mass = normalizePositive(density);
  return { density, mass };
}

/** Computes reverse KL(q || p), forward KL(p || q), and ELBO = log Z - KL(q || p) in natural nats. */
export function variationalMetrics(mu: number, sigma: number): {
  reverseKl: number;
  forwardKl: number;
  elbo: number;
  logZ: number;
} {
  const { z, mass: p } = targetPosteriorGrid();
  const { mass: q } = gaussianOnGrid(z, mu, sigma);
  let reverseKl = 0;
  let forwardKl = 0;
  for (let i = 0; i < z.length; i++) {
    const pi = p[i];
    const qi = q[i];
    const safeP = Math.max(pi, 1e-18);
    const safeQ = Math.max(qi, 1e-18);
    if (qi > 1e-18) reverseKl += qi * Math.log(safeQ / safeP);
    if (pi > 1e-18) forwardKl += pi * Math.log(safeP / safeQ);
  }
  return {
    reverseKl,
    forwardKl,
    elbo: VARIATIONAL_LOG_Z - reverseKl,
    logZ: VARIATIONAL_LOG_Z,
  };
}
