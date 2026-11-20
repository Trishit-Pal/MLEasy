// A Gaussian mixture in two dimensions, fitted with the EM algorithm.
// The data is described as a sum of bells. Each bell has a share (weight), a middle (mean) and a shape (covariance).
// E step: every point is shared out between the bells. M step: every bell is fitted to its share of the points.
// Tested against scikit-learn's GaussianMixture, round by round from the same start (tests/ml/gmm.test.ts).

import { plusPlusStart } from './kmeans';
import type { Point } from './linearRegression';

/** A 2 × 2 matrix: [[spread of x, how x and y go together], [the same, spread of y]]. */
export type Matrix2 = [[number, number], [number, number]];

export type Mixture = { weights: number[]; means: Point[]; covariances: Matrix2[] };

export type GmmStep = Mixture & {
  /** 'start': the first bells. Then 'E' (the points are shared out) and 'M' (the bells are fitted) take turns. */
  phase: 'start' | 'E' | 'M';
  /** responsibilities[i][k]: the share of point i that belongs to bell k. Empty at the start. */
  responsibilities: number[][];
  /** how well the bells of this step describe the points: the mean of the logarithm of the density at every point */
  logLikelihood: number;
};

export const MAX_GMM_ROUNDS = 100;
const REG_COVAR = 1e-6;
const DEFAULT_TOLERANCE = 1e-6;
const TINY = 10 * Number.EPSILON;
const identity = (): Matrix2 => [[1, 0], [0, 1]];

/** The logarithm of the height of one bell at the point p. */
function logDensity(p: Point, mean: Point, [[a, b], [c, d]]: Matrix2): number {
  const det = Math.max(a * d - b * c, 1e-300);
  const dx = p.x - mean.x;
  const dy = p.y - mean.y;
  // (dx, dy) × inverse matrix × (dx, dy): the squared distance from the middle, measured in spreads
  const squared = (d * dx * dx - (b + c) * dx * dy + a * dy * dy) / det;
  return -0.5 * squared - Math.log(2 * Math.PI) - 0.5 * Math.log(det);
}

/** The height of one bell at the point p. */
export function gaussianDensity(p: Point, mean: Point, covariance: Matrix2): number {
  return Math.exp(logDensity(p, mean, covariance));
}

/** log(share × height) for every bell, and the logarithm of their sum (computed so that tiny numbers do not vanish). */
function logParts(model: Mixture, p: Point): { parts: number[]; total: number } {
  const parts = model.means.map((mean, k) => Math.log(model.weights[k]) + logDensity(p, mean, model.covariances[k]));
  const top = Math.max(...parts);
  if (!Number.isFinite(top)) return { parts, total: top };
  return { parts, total: top + Math.log(parts.reduce((sum, part) => sum + Math.exp(part - top), 0)) };
}

/** The height of the whole mixture at p: the sum of the bells, each times its share. */
export function mixtureDensity(model: Mixture, p: Point): number {
  return Math.exp(logParts(model, p).total);
}

/** The shares of the point p: for every bell, its part of the mixture's height at p. They add up to 1. */
export function responsibilitiesOf(model: Mixture, p: Point): number[] {
  const { parts, total } = logParts(model, p);
  if (!Number.isFinite(total)) return parts.map(() => 1 / parts.length);
  return parts.map((part) => Math.exp(part - total));
}

export function meanLogLikelihood(model: Mixture, points: Point[]): number {
  if (points.length === 0) return 0;
  return points.reduce((sum, p) => sum + logParts(model, p).total, 0) / points.length;
}

/** The M step: every bell gets the share, the middle and the shape of the points that belong to it. */
function fitBells(points: Point[], responsibilities: number[][], k: number): Mixture {
  const n = points.length;
  const amounts = Array.from({ length: k }, (_, j) => responsibilities.reduce((sum, row) => sum + row[j], 0) + TINY);
  const totalAmount = amounts.reduce((sum, amount) => sum + amount, 0);
  const means = amounts.map((amount, j) => ({
    x: points.reduce((sum, p, i) => sum + responsibilities[i][j] * p.x, 0) / amount,
    y: points.reduce((sum, p, i) => sum + responsibilities[i][j] * p.y, 0) / amount,
  }));
  const covariances = amounts.map((amount, j): Matrix2 => {
    let xx = 0;
    let xy = 0;
    let yy = 0;
    for (let i = 0; i < n; i++) {
      const dx = points[i].x - means[j].x;
      const dy = points[i].y - means[j].y;
      xx += responsibilities[i][j] * dx * dx;
      xy += responsibilities[i][j] * dx * dy;
      yy += responsibilities[i][j] * dy * dy;
    }
    // a tiny amount on the diagonal keeps a bell from shrinking to nothing when it sits on a single point
    return [[xx / amount + REG_COVAR, xy / amount], [xy / amount, yy / amount + REG_COVAR]];
  });
  return { weights: amounts.map((amount) => amount / totalAmount), means, covariances };
}

export type GmmOptions = {
  /** the starting middles; without them, k points are chosen that lie far apart (as in k-means++) */
  means?: Point[];
  seed: number;
  maxRounds?: number;
  /** stop when a round improves the log-likelihood by less than this; 0 = never stop early */
  tolerance?: number;
};

/** Runs EM and returns every step. The bells start round, with a spread of 1 and equal shares. */
export function runGmm(points: Point[], k: number, options: GmmOptions): GmmStep[] {
  if (points.length === 0) return [];
  const count = Math.min(points.length, Math.max(1, Number.isFinite(k) ? Math.round(k) : 1));
  const given = options.means?.slice(0, count) ?? [];
  const isUsable = given.length === count && given.every((p) => Number.isFinite(p.x) && Number.isFinite(p.y));
  const maxRounds = Math.min(MAX_GMM_ROUNDS, Math.max(0, Math.round(options.maxRounds ?? MAX_GMM_ROUNDS)));
  const tolerance = options.tolerance ?? DEFAULT_TOLERANCE;

  let model: Mixture = {
    weights: Array.from({ length: count }, () => 1 / count),
    means: isUsable ? given : plusPlusStart(points, count, options.seed),
    covariances: Array.from({ length: count }, identity),
  };
  let logLikelihood = meanLogLikelihood(model, points);
  const steps: GmmStep[] = [{ ...model, phase: 'start', responsibilities: [], logLikelihood }];

  for (let round = 0; round < maxRounds; round++) {
    const responsibilities = points.map((p) => responsibilitiesOf(model, p));
    steps.push({ ...model, phase: 'E', responsibilities, logLikelihood });

    model = fitBells(points, responsibilities, count);
    const next = meanLogLikelihood(model, points);
    steps.push({ ...model, phase: 'M', responsibilities, logLikelihood: next });
    const gain = next - logLikelihood;
    logLikelihood = next;
    if (tolerance > 0 && gain < tolerance) break;
  }
  return steps;
}

/**
 * The line around a bell at a given number of spreads from its middle (an ellipse), as a closed path.
 * The long direction of the ellipse is the direction in which the bell is widest.
 */
export function ellipseOf(mean: Point, [[a, b], [, d]]: Matrix2, spreads: number, corners = 48): Point[] {
  const middle = (a + d) / 2;
  const half = Math.sqrt(((a - d) / 2) ** 2 + b * b);
  const long = Math.sqrt(Math.max(0, middle + half)) * spreads;
  const short = Math.sqrt(Math.max(0, middle - half)) * spreads;
  const angle = 0.5 * Math.atan2(2 * b, a - d);
  const cos = Math.cos(angle);
  const sin = Math.sin(angle);
  return Array.from({ length: corners + 1 }, (_, i) => {
    const t = (2 * Math.PI * (i % corners)) / corners;
    const along = long * Math.cos(t);
    const across = short * Math.sin(t);
    return { x: mean.x + along * cos - across * sin, y: mean.y + along * sin + across * cos };
  });
}
