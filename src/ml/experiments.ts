// Markov chains, Monte Carlo estimation, Bayesian Beta-Binomial inference, A/B testing power/tests,
// peeking & multiple-metric false alarms, calibration curves, Brier score, log loss, and class imbalance.
// Verified against NumPy, SciPy, statsmodels and scikit-learn in tests/ml/experiments.test.ts.

import { betaPdf } from './distributions';
import { normalQuantile, regIncompleteBeta, stdNormalCdf } from './inference';
import { mulberry32 } from './rng';

export function stepMarkovChain(start: number[], matrix: number[][], steps: number): number[][] {
  const k = start.length;
  const history: number[][] = [[...start]];
  let current = [...start];
  for (let s = 0; s < steps; s++) {
    const next = new Array<number>(k).fill(0);
    for (let i = 0; i < k; i++) {
      for (let j = 0; j < k; j++) {
        next[j] += current[i] * matrix[i][j];
      }
    }
    history.push(next);
    current = next;
  }
  return history;
}

export function stationaryDistribution(matrix: number[][], tol = 1e-13, maxIter = 5000): number[] {
  const k = matrix.length;
  let dist = new Array<number>(k).fill(1 / k);
  for (let iter = 0; iter < maxIter; iter++) {
    const next = new Array<number>(k).fill(0);
    for (let i = 0; i < k; i++) {
      for (let j = 0; j < k; j++) {
        next[j] += dist[i] * matrix[i][j];
      }
    }
    const maxDiff = Math.max(...next.map((v, i) => Math.abs(v - dist[i])));
    dist = next;
    if (maxDiff < tol) break;
  }
  const sum = dist.reduce((a, b) => a + b, 0);
  return dist.map((v) => v / sum);
}

export function monteCarloPi(count: number, seed: number): {
  points: { x: number; y: number; inside: boolean }[];
  insideCount: number;
  piEstimate: number;
  stdError: number;
} {
  const rand = mulberry32(seed);
  const points: { x: number; y: number; inside: boolean }[] = [];
  let insideCount = 0;
  for (let i = 0; i < count; i++) {
    const x = rand();
    const y = rand();
    const inside = x * x + y * y <= 1;
    if (inside) insideCount += 1;
    points.push({ x, y, inside });
  }
  const pHat = insideCount / count;
  const piEstimate = 4 * pHat;
  const stdError = 4 * Math.sqrt((pHat * (1 - pHat)) / count);
  return { points, insideCount, piEstimate, stdError };
}

export function betaCdf(x: number, a: number, b: number): number {
  if (x <= 0) return 0;
  if (x >= 1) return 1;
  return regIncompleteBeta(x, a, b);
}

export function betaQuantile(p: number, a: number, b: number): number {
  if (!(p > 0 && p < 1)) throw new RangeError('probability p must lie in (0, 1)');
  let lo = 0;
  let hi = 1;
  for (let i = 0; i < 80; i++) {
    const mid = 0.5 * (lo + hi);
    if (betaCdf(mid, a, b) < p) lo = mid;
    else hi = mid;
    if (hi - lo <= 1e-13) break;
  }
  return 0.5 * (lo + hi);
}

export function betaBinomialPosterior(opts: {
  alpha0: number;
  beta0: number;
  successes: number;
  trials: number;
  confidence?: number;
}): {
  alphaPost: number;
  betaPost: number;
  mean: number;
  mode: number | null;
  variance: number;
  ci: [number, number];
  mle: number;
} {
  const { alpha0, beta0, successes, trials, confidence = 0.95 } = opts;
  const alphaPost = alpha0 + successes;
  const betaPost = beta0 + (trials - successes);
  const total = alphaPost + betaPost;
  const mean = alphaPost / total;
  const mode = alphaPost > 1 && betaPost > 1 ? (alphaPost - 1) / (total - 2) : null;
  const variance = (alphaPost * betaPost) / (total * total * (total + 1));
  const tail = (1 - confidence) / 2;
  const ci: [number, number] = [betaQuantile(tail, alphaPost, betaPost), betaQuantile(1 - tail, alphaPost, betaPost)];
  return { alphaPost, betaPost, mean, mode, variance, ci, mle: successes / trials };
}

export function betaCurve(a: number, b: number, steps = 90): { x: number; density: number }[] {
  const out: { x: number; density: number }[] = [];
  for (let i = 1; i < steps; i++) {
    const x = i / steps;
    out.push({ x, density: betaPdf(x, a, b) });
  }
  return out;
}

export function bayesScreening(prevalence: number, sensitivity: number, fpr: number): {
  pPositive: number;
  pDiseaseGivenPositive: number;
} {
  const pPositive = prevalence * sensitivity + (1 - prevalence) * fpr;
  const pDiseaseGivenPositive = pPositive > 0 ? (prevalence * sensitivity) / pPositive : 0;
  return { pPositive, pDiseaseGivenPositive };
}

export function abSampleSizePerArm(opts: {
  p0: number;
  mde: number;
  alpha: number;
  power: number;
}): { nExact: number; nPerArm: number } {
  const { p0, mde, alpha, power } = opts;
  const p1 = p0 + mde;
  const pBar = 0.5 * (p0 + p1);
  const zAlpha = normalQuantile(1 - alpha / 2);
  const zBeta = normalQuantile(power);
  const num = zAlpha * Math.sqrt(2 * pBar * (1 - pBar)) + zBeta * Math.sqrt(p0 * (1 - p0) + p1 * (1 - p1));
  const nExact = (num / mde) ** 2;
  return { nExact, nPerArm: Math.ceil(nExact) };
}

export function abMdeForSampleSize(opts: {
  nPerArm: number;
  p0: number;
  alpha: number;
  power: number;
}): number {
  const { nPerArm, p0, alpha, power } = opts;
  let lo = 0.0005;
  let hi = Math.min(0.45, 0.99 - p0);
  for (let i = 0; i < 80; i++) {
    const mid = 0.5 * (lo + hi);
    const { nExact } = abSampleSizePerArm({ p0, mde: mid, alpha, power });
    if (nExact > nPerArm) lo = mid;
    else hi = mid;
  }
  return 0.5 * (lo + hi);
}

export function twoProportionTest(opts: {
  nA: number;
  kA: number;
  nB: number;
  kB: number;
  confidence?: number;
}): {
  pA: number;
  pB: number;
  diff: number;
  zStat: number;
  pValue: number;
  ci: [number, number];
} {
  const { nA, kA, nB, kB, confidence = 0.95 } = opts;
  const pA = kA / nA;
  const pB = kB / nB;
  const diff = pB - pA;
  const pPool = (kA + kB) / (nA + nB);
  const sePool = Math.sqrt(pPool * (1 - pPool) * (1 / nA + 1 / nB));
  const zStat = sePool > 0 ? diff / sePool : 0;
  const pValue = 2 * (1 - stdNormalCdf(Math.abs(zStat)));

  const seUnpooled = Math.sqrt((pA * (1 - pA)) / nA + (pB * (1 - pB)) / nB);
  const zCrit = normalQuantile(1 - (1 - confidence) / 2);
  const ci: [number, number] = [diff - zCrit * seUnpooled, diff + zCrit * seUnpooled];
  return { pA, pB, diff, zStat, pValue, ci };
}

export function multiMetricFalseAlarm(m: number, alpha: number): {
  expectedFalseWins: number;
  anyFalseWinProb: number;
} {
  return {
    expectedFalseWins: m * alpha,
    anyFalseWinProb: 1 - Math.pow(1 - alpha, m),
  };
}

export function simulateAaPeeking(opts: {
  looks: number;
  experiments: number;
  usersPerLook: number;
  baseRate: number;
  alpha: number;
  seed: number;
}): {
  naiveFalseWinRate: number;
  sequentialFalseWinRate: number;
  lookRates: { look: number; cumulativeNaive: number; cumulativeSequential: number }[];
  samplePaths: { look: number; pValues: number[] }[];
} {
  const { looks, experiments, usersPerLook, baseRate, alpha, seed } = opts;
  const rand = mulberry32(seed);
  let naiveHits = 0;
  let seqHits = 0;
  const naivePerLook = new Array<number>(looks).fill(0);
  const seqPerLook = new Array<number>(looks).fill(0);
  const samplePaths: { look: number; pValues: number[] }[] = Array.from({ length: looks }, (_, i) => ({
    look: i + 1,
    pValues: [],
  }));
  // Pocock-like conservative sequential look threshold alpha / looks
  const seqAlpha = alpha / looks;

  for (let exp = 0; exp < experiments; exp++) {
    let kA = 0;
    let kB = 0;
    let trippedNaive = false;
    let trippedSeq = false;
    for (let look = 0; look < looks; look++) {
      for (let u = 0; u < usersPerLook; u++) {
        if (rand() < baseRate) kA += 1;
        if (rand() < baseRate) kB += 1;
      }
      const nCum = (look + 1) * usersPerLook;
      const { pValue } = twoProportionTest({ nA: nCum, kA, nB: nCum, kB });
      if (exp < 5) samplePaths[look].pValues.push(pValue);
      if (!trippedNaive && pValue <= alpha) trippedNaive = true;
      if (!trippedSeq && pValue <= seqAlpha) trippedSeq = true;
      if (trippedNaive) naivePerLook[look] += 1;
      if (trippedSeq) seqPerLook[look] += 1;
    }
    if (trippedNaive) naiveHits += 1;
    if (trippedSeq) seqHits += 1;
  }

  return {
    naiveFalseWinRate: naiveHits / experiments,
    sequentialFalseWinRate: seqHits / experiments,
    lookRates: naivePerLook.map((cnt, idx) => ({
      look: idx + 1,
      cumulativeNaive: cnt / experiments,
      cumulativeSequential: seqPerLook[idx] / experiments,
    })),
    samplePaths,
  };
}

export function scaleTemperature(probs: number[], temperature: number): number[] {
  return probs.map((p) => {
    const clipped = Math.min(0.999999, Math.max(0.000001, p));
    const logit = Math.log(clipped / (1 - clipped));
    return 1 / (1 + Math.exp(-logit / temperature));
  });
}

export function brierScore(yTrue: number[], probs: number[]): number {
  const n = yTrue.length;
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const diff = probs[i] - yTrue[i];
    sum += diff * diff;
  }
  return sum / n;
}

export function binaryLogLoss(yTrue: number[], probs: number[]): number {
  const eps = 1e-15;
  const n = yTrue.length;
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const p = Math.min(1 - eps, Math.max(eps, probs[i]));
    sum -= yTrue[i] * Math.log(p) + (1 - yTrue[i]) * Math.log(1 - p);
  }
  return sum / n;
}

export function rocAuc(yTrue: number[], scores: number[]): number {
  let posPairs = 0;
  let wins = 0;
  for (let i = 0; i < yTrue.length; i++) {
    if (yTrue[i] !== 1) continue;
    for (let j = 0; j < yTrue.length; j++) {
      if (yTrue[j] !== 0) continue;
      posPairs += 1;
      if (scores[i] > scores[j]) wins += 1;
      else if (scores[i] === scores[j]) wins += 0.5;
    }
  }
  return posPairs > 0 ? wins / posPairs : 0.5;
}

export function calibrationBins(
  yTrue: number[],
  probs: number[],
  nBins = 3,
): { probPred: number[]; probTrue: number[]; counts: number[] } {
  const sumPred = new Array<number>(nBins).fill(0);
  const sumTrue = new Array<number>(nBins).fill(0);
  const counts = new Array<number>(nBins).fill(0);

  for (let i = 0; i < yTrue.length; i++) {
    const p = probs[i];
    // Matches sklearn calibration_curve(..., strategy='uniform') closed top bin
    let bin = Math.floor(p * nBins);
    if (bin >= nBins) bin = nBins - 1;
    if (bin < 0) bin = 0;
    sumPred[bin] += p;
    sumTrue[bin] += yTrue[i];
    counts[bin] += 1;
  }

  const probPred: number[] = [];
  const probTrue: number[] = [];
  const outCounts: number[] = [];
  for (let b = 0; b < nBins; b++) {
    if (counts[b] > 0) {
      probPred.push(sumPred[b] / counts[b]);
      probTrue.push(sumTrue[b] / counts[b]);
      outCounts.push(counts[b]);
    }
  }
  return { probPred, probTrue, counts: outCounts };
}

export function precisionUnderPrevalence(tpr: number, fpr: number, prevalence: number): {
  precision: number;
  accuracyAtCutoff: number;
  naiveAllNegativeAccuracy: number;
} {
  const tp = tpr * prevalence;
  const fp = fpr * (1 - prevalence);
  const tn = (1 - fpr) * (1 - prevalence);
  const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
  return {
    precision,
    accuracyAtCutoff: tp + tn,
    naiveAllNegativeAccuracy: 1 - prevalence,
  };
}
