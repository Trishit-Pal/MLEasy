// Logistic regression for two classes (labels 0 and 1) and two inputs.
// Tested against scikit-learn's LogisticRegression without a penalty (tests/ml/logistic.test.ts).

import type { Labelled } from './classData';
import type { Point } from './linearRegression';

/** The model: the score is z = w[0]*x + w[1]*y + b, and the chance of class 1 is sigmoid(z). In the units of the data. */
export type LogisticModel = { w: [number, number]; b: number };

const SMALLEST_CHANCE = 1e-12; // a chance is never taken as exactly 0 or 1, so the loss never becomes infinite
const NEWTON_STEPS = 60;
const TOO_SURE = 30; // a score this far from 0 (in scaled units) means the weights are growing without limit

/** Squeezes any number into the range 0 to 1. Written so that e^z never overflows. */
export function sigmoid(z: number): number {
  if (z >= 0) return 1 / (1 + Math.exp(-z));
  const e = Math.exp(z);
  return e / (1 + e);
}

/** The chance (0 to 1) that the point belongs to class 1. */
export function probability(model: LogisticModel, p: Point): number {
  return sigmoid(model.w[0] * p.x + model.w[1] * p.y + model.b);
}

/** The average of -ln(chance given to the right class). 0 would be perfect; ln 2 = 0.693 is a coin flip. */
export function logLoss(points: Labelled[], model: LogisticModel): number {
  if (points.length === 0) return 0;
  let total = 0;
  for (const p of points) {
    const chance = Math.min(1 - SMALLEST_CHANCE, Math.max(SMALLEST_CHANCE, probability(model, p)));
    total -= Math.log(p.label === 1 ? chance : 1 - chance);
  }
  return total / points.length;
}

const hasBothClasses = (points: Labelled[]) => points.some((p) => p.label === 1) && points.some((p) => p.label !== 1);

/** The inputs scaled to mean 0 and spread 1 (training works much better on them), and the way back to the data's units. */
function scaled(points: Labelled[]) {
  const mean = (values: number[]) => values.reduce((sum, v) => sum + v, 0) / values.length;
  const centre = [mean(points.map((p) => p.x)), mean(points.map((p) => p.y))];
  const spread = [
    Math.sqrt(mean(points.map((p) => (p.x - centre[0]) ** 2))),
    Math.sqrt(mean(points.map((p) => (p.y - centre[1]) ** 2))),
  ];
  // an input that never changes carries no information: it is left out (its weight stays 0)
  const rows = points.map((p) => [spread[0] > 0 ? (p.x - centre[0]) / spread[0] : 0, spread[1] > 0 ? (p.y - centre[1]) / spread[1] : 0]);
  const toDataUnits = (w: number[], b: number): LogisticModel => {
    const w0 = spread[0] > 0 ? w[0] / spread[0] : 0;
    const w1 = spread[1] > 0 ? w[1] / spread[1] : 0;
    return { w: [w0, w1], b: b - w0 * centre[0] - w1 * centre[1] };
  };
  return { rows, labels: points.map((p) => (p.label === 1 ? 1 : 0)), toDataUnits };
}

export type LogisticRun = {
  /** the model before the first step and after every step */
  history: LogisticModel[];
  losses: number[];
  /** true when the last model puts every point on the right side: then the weights can grow for ever */
  separable: boolean;
};

/** Trains by gradient descent, starting with all weights at 0. Returns null when there are not two classes. */
export function runLogistic(points: Labelled[], learningRate: number, steps: number): LogisticRun | null {
  if (!hasBothClasses(points)) return null;
  const { rows, labels, toDataUnits } = scaled(points);
  const n = rows.length;
  const rate = Number.isFinite(learningRate) && learningRate > 0 ? learningRate : 0;
  const count = Number.isFinite(steps) ? Math.max(0, Math.round(steps)) : 0;

  const w = [0, 0];
  let b = 0;
  const history = [toDataUnits(w, b)];
  for (let step = 0; step < count; step++) {
    const gradient = [0, 0, 0];
    for (let i = 0; i < n; i++) {
      const error = sigmoid(w[0] * rows[i][0] + w[1] * rows[i][1] + b) - labels[i]; // predicted chance minus the right answer
      gradient[0] += error * rows[i][0];
      gradient[1] += error * rows[i][1];
      gradient[2] += error;
    }
    w[0] -= (rate * gradient[0]) / n;
    w[1] -= (rate * gradient[1]) / n;
    b -= (rate * gradient[2]) / n;
    history.push(toDataUnits(w, b));
  }

  const last = history[history.length - 1];
  return {
    history,
    losses: history.map((model) => logLoss(points, model)),
    separable: points.every((p) => probability(last, p) > 0.5 === (p.label === 1)),
  };
}

/** Solves a small set of linear equations (3 unknowns here) by elimination. Returns null when there is no single answer. */
function solve(matrix: number[][], rhs: number[]): number[] | null {
  const size = rhs.length;
  const a = matrix.map((row, i) => [...row, rhs[i]]);
  for (let col = 0; col < size; col++) {
    let pivot = col;
    for (let row = col + 1; row < size; row++) if (Math.abs(a[row][col]) > Math.abs(a[pivot][col])) pivot = row;
    if (Math.abs(a[pivot][col]) < 1e-12) return null;
    [a[col], a[pivot]] = [a[pivot], a[col]];
    for (let row = col + 1; row < size; row++) {
      const factor = a[row][col] / a[col][col];
      for (let k = col; k <= size; k++) a[row][k] -= factor * a[col][k];
    }
  }
  const x = new Array<number>(size).fill(0);
  for (let row = size - 1; row >= 0; row--) {
    let sum = a[row][size];
    for (let k = row + 1; k < size; k++) sum -= a[row][k] * x[k];
    x[row] = sum / a[row][row];
  }
  return x;
}

/**
 * The best logistic model (the one with the smallest log loss), found with Newton's method.
 * Returns null when there is no best model: fewer than two classes, or two groups that a straight line
 * separates perfectly (then bigger weights are always a little better, without end).
 */
export function fitLogistic(points: Labelled[]): LogisticModel | null {
  if (!hasBothClasses(points)) return null;
  const { rows, labels, toDataUnits } = scaled(points);
  const used = [0, 1].filter((j) => rows.some((row) => row[j] !== 0)); // inputs that really change
  const features = rows.map((row) => [...used.map((j) => row[j]), 1]); // the last column of ones carries the intercept
  const size = used.length + 1;
  let theta = new Array<number>(size).fill(0);

  for (let step = 0; step < NEWTON_STEPS; step++) {
    const gradient = new Array<number>(size).fill(0);
    const curvature = Array.from({ length: size }, () => new Array<number>(size).fill(0));
    for (let i = 0; i < features.length; i++) {
      const chance = sigmoid(features[i].reduce((sum, value, k) => sum + value * theta[k], 0));
      for (let k = 0; k < size; k++) {
        gradient[k] += (chance - labels[i]) * features[i][k];
        for (let m = 0; m < size; m++) curvature[k][m] += chance * (1 - chance) * features[i][k] * features[i][m];
      }
    }
    const move = solve(curvature, gradient);
    if (!move) return null;
    theta = theta.map((value, k) => value - move[k]);
    if (theta.some((value) => !Number.isFinite(value) || Math.abs(value) > TOO_SURE)) return null; // growing without limit
    if (Math.max(...move.map(Math.abs)) < 1e-12) break;
  }

  const w = [0, 0];
  used.forEach((j, k) => (w[j] = theta[k]));
  return toDataUnits(w, theta[size - 1]);
}
