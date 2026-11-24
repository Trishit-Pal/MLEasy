// A support vector machine for two groups and two inputs, with a linear or an RBF kernel.
// Solved with SMO: again and again, the two points that break the rules the most are corrected together.
// Tested against scikit-learn's SVC (tests/ml/svm.test.ts). Group 1 is one side; every other group is the other side.

import type { Labelled } from './classData';
import type { Point } from './linearRegression';

/** 'linear' gives a straight border. 'rbf' measures how close two points are, and gives a curved border. */
export type Kernel = 'linear' | 'rbf';

export type SvmModel = {
  /** one number per point; it is above 0 only for the support vectors */
  alphas: number[];
  b: number;
  /** the indexes of the points that hold the border in place */
  supportVectors: number[];
  /** linear kernel only: the border is w[0]*x + w[1]*y + b = 0 */
  w: [number, number] | null;
  /** linear kernel only: the width of the street between the two margin lines */
  margin: number | null;
  /** positive on the side of group 1, negative on the other side; +1 and -1 are the edges of the street */
  decision(p: Point): number;
  /** 1 for the side of group 1, else 0 */
  predict(p: Point): number;
  /** false when the search was stopped before it had finished */
  converged: boolean;
  iterations: number;
};

const MAX_ITERATIONS = 200_000;
const TOLERANCE = 1e-4;
const IS_SUPPORT = 1e-8;

/** Rounding can leave a value a hair away from 0 or from the limit. Then it is put exactly on it, so that the point counts as "at its limit". */
function snap(value: number, limit: number): number {
  const near = 1e-12 * Math.max(1, limit);
  if (value < near) return 0;
  if (value > limit - near) return limit;
  return value;
}

function kernelValue(kernel: Kernel, gamma: number, a: Point, b: Point): number {
  if (kernel === 'linear') return a.x * b.x + a.y * b.y;
  return Math.exp(-gamma * ((a.x - b.x) ** 2 + (a.y - b.y) ** 2));
}

/**
 * Fits the machine. `C` says how much a point on the wrong side of its margin costs (large C: a narrow street with few
 * mistakes). `gamma` (RBF only) says how fast closeness fades with distance. Returns null without two groups.
 */
export function fitSvm(points: Labelled[], kernel: Kernel, C: number, gamma: number): SvmModel | null {
  const side = points.map((p) => (p.label === 1 ? 1 : -1));
  if (!side.includes(1) || !side.includes(-1)) return null;
  const cost = Number.isFinite(C) && C > 0 ? C : 1;
  const width = Number.isFinite(gamma) && gamma > 0 ? gamma : 1;
  const solver: Solver = {
    side,
    K: points.map((a) => points.map((b) => kernelValue(kernel, width, a, b))),
    alphas: new Array<number>(points.length).fill(0),
    // F[k] = (sum of alpha * side * K) - side[k]: the decision value without b, minus the wanted side
    F: side.map((s) => -s),
    cost,
  };

  let iterations = 0;
  let converged = false;
  let pair: Pair = { i: -1, j: -1, high: 0, low: 0 };
  while (iterations < MAX_ITERATIONS) {
    pair = pickPair(solver);
    if (pair.i < 0 || pair.j < 0 || pair.high - pair.low < TOLERANCE) {
      converged = true;
      break;
    }
    iterations++;
    if (!updatePair(solver, pair.i, pair.j)) break; // nothing can move any more: stop instead of looping for ever
  }

  const { alphas } = solver;
  const b = biasFrom(pair.high, pair.low);
  const supportVectors = supportVectorsOf(alphas);
  const decision = (p: Point) => supportVectors.reduce((sum, index) => sum + alphas[index] * side[index] * kernelValue(kernel, width, points[index], p), b);
  const w = kernel === 'linear' ? weightVector(points, alphas, side, supportVectors) : null;
  const length = w ? Math.hypot(w[0], w[1]) : 0;

  return {
    alphas,
    b,
    supportVectors,
    w,
    margin: w && length > 0 ? 2 / length : null,
    decision,
    predict: (p) => (decision(p) > 0 ? 1 : 0),
    converged,
    iterations,
  };
}

/** The numbers that SMO works on. They are changed in place, step after step. */
type Solver = { side: number[]; K: number[][]; alphas: number[]; F: number[]; cost: number };

/** The pair to correct next, with the largest -F among the points that may move "up" and the smallest among those that may move "down". */
type Pair = { i: number; j: number; high: number; low: number };

/** The two points that break the rules the most. i or j is -1 when no point can move that way. */
function pickPair({ side, alphas, F, cost }: Solver): Pair {
  let i = -1;
  let j = -1;
  let high = -Infinity;
  let low = Infinity;
  for (let t = 0; t < side.length; t++) {
    const canGoUp = side[t] === 1 ? alphas[t] < cost : alphas[t] > 0;
    const canGoDown = side[t] === 1 ? alphas[t] > 0 : alphas[t] < cost;
    if (canGoUp && -F[t] > high) {
      high = -F[t];
      i = t;
    }
    if (canGoDown && -F[t] < low) {
      low = -F[t];
      j = t;
    }
  }
  return { i, j, high, low };
}

/** Changes alpha[i] and alpha[j] together, so that the sum of alpha * side stays 0. False when neither of them can move. */
function updatePair({ side, K, alphas, F, cost }: Solver, i: number, j: number): boolean {
  const curve = Math.max(1e-12, K[i][i] + K[j][j] - 2 * K[i][j]);
  const sameSide = side[i] === side[j];
  const lowest = sameSide ? Math.max(0, alphas[i] + alphas[j] - cost) : Math.max(0, alphas[j] - alphas[i]);
  const highest = sameSide ? Math.min(cost, alphas[i] + alphas[j]) : Math.min(cost, cost + alphas[j] - alphas[i]);
  const nextJ = snap(Math.min(highest, Math.max(lowest, alphas[j] + (side[j] * (F[i] - F[j])) / curve)), cost);
  const nextI = snap(alphas[i] + side[i] * side[j] * (alphas[j] - nextJ), cost);
  const changeI = (nextI - alphas[i]) * side[i];
  const changeJ = (nextJ - alphas[j]) * side[j];
  if (changeI === 0 && changeJ === 0) return false;
  alphas[i] = nextI;
  alphas[j] = nextJ;
  for (let k = 0; k < F.length; k++) F[k] += changeI * K[i][k] + changeJ * K[j][k];
  return true;
}

/** b lies in the middle between the last high and low; when one of them is missing, it is the other one. */
function biasFrom(high: number, low: number): number {
  return Number.isFinite(high) && Number.isFinite(low) ? (high + low) / 2 : Number.isFinite(high) ? high : Number.isFinite(low) ? low : 0;
}

/** The points whose alpha is above 0, judged against the largest alpha: with inputs in the thousands all the alphas are tiny numbers. */
function supportVectorsOf(alphas: number[]): number[] {
  const largest = Math.max(...alphas);
  return alphas.flatMap((alpha, index) => (alpha > IS_SUPPORT * Math.max(largest, Number.MIN_VALUE) ? [index] : []));
}

/** Linear kernel: the weights of the border, the sum of alpha * side * point over the support vectors. */
function weightVector(points: Labelled[], alphas: number[], side: number[], supportVectors: number[]): [number, number] {
  const w: [number, number] = [0, 0];
  for (const index of supportVectors) {
    w[0] += alphas[index] * side[index] * points[index].x;
    w[1] += alphas[index] * side[index] * points[index].y;
  }
  return w;
}
