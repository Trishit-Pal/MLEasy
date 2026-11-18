// Softmax regression: logistic regression for more than two classes (labels 0, 1, 2, ...) and two inputs.
// Tested against scikit-learn's LogisticRegression without a penalty (tests/ml/softmax.test.ts).

import type { Labelled } from './classData';
import type { Point } from './linearRegression';

/** One row of weights and one intercept for each class. The score of class k is W[k][0]*x + W[k][1]*y + b[k]. In the units of the data. */
export type SoftmaxModel = { W: [number, number][]; b: number[] };

const SMALLEST_CHANCE = 1e-12; // a chance is never taken as exactly 0, so the loss never becomes infinite

/** Turns one score per class into chances that add up to 1. The biggest score gets the biggest chance. */
export function softmax(scores: number[]): number[] {
  if (scores.length === 0) return [];
  const top = Math.max(...scores); // taking the biggest score away first keeps e^score from overflowing
  const powers = scores.map((score) => Math.exp(score - top));
  const total = powers.reduce((sum, value) => sum + value, 0);
  return powers.map((value) => value / total);
}

/** The chance of every class for one point. */
export function classChances(model: SoftmaxModel, p: Point): number[] {
  return softmax(model.W.map((w, k) => w[0] * p.x + w[1] * p.y + model.b[k]));
}

/** The class with the highest chance. A tie goes to the lower class number. */
export function predictClass(model: SoftmaxModel, p: Point): number {
  const chances = classChances(model, p);
  return chances.reduce((best, value, k) => (value > chances[best] ? k : best), 0);
}

/** The average of -ln(chance given to the right class). 0 would be perfect. */
export function crossEntropy(points: Labelled[], model: SoftmaxModel): number {
  if (points.length === 0) return 0;
  let total = 0;
  for (const p of points) total -= Math.log(Math.max(SMALLEST_CHANCE, classChances(model, p)[p.label] ?? 0));
  return total / points.length;
}

export type SoftmaxRun = {
  /** the model before the first step and after every step */
  history: SoftmaxModel[];
  losses: number[];
};

/**
 * Trains by gradient descent, starting with all weights at 0. `classes` is how many classes the model has
 * (a class without examples is allowed). Returns null when the points hold fewer than two different classes.
 */
export function runSoftmax(points: Labelled[], classes: number, learningRate: number, steps: number): SoftmaxRun | null {
  if (new Set(points.map((p) => p.label)).size < 2) return null;
  const n = points.length;
  const rate = Number.isFinite(learningRate) && learningRate > 0 ? learningRate : 0;
  const count = Number.isFinite(steps) ? Math.max(0, Math.round(steps)) : 0;

  // the inputs scaled to mean 0 and spread 1: training works much better on them
  const mean = (values: number[]) => values.reduce((sum, v) => sum + v, 0) / values.length;
  const centre = [mean(points.map((p) => p.x)), mean(points.map((p) => p.y))];
  const spread = [
    Math.sqrt(mean(points.map((p) => (p.x - centre[0]) ** 2))),
    Math.sqrt(mean(points.map((p) => (p.y - centre[1]) ** 2))),
  ];
  const rows = points.map((p) => [spread[0] > 0 ? (p.x - centre[0]) / spread[0] : 0, spread[1] > 0 ? (p.y - centre[1]) / spread[1] : 0]);

  const W = Array.from({ length: classes }, () => [0, 0]);
  const b = new Array<number>(classes).fill(0);
  /** the current weights, written for the data's own units */
  const snapshot = (): SoftmaxModel => {
    const rowsOut = W.map((w): [number, number] => [spread[0] > 0 ? w[0] / spread[0] : 0, spread[1] > 0 ? w[1] / spread[1] : 0]);
    return { W: rowsOut, b: b.map((value, k) => value - rowsOut[k][0] * centre[0] - rowsOut[k][1] * centre[1]) };
  };

  const history = [snapshot()];
  for (let step = 0; step < count; step++) {
    const gradW = Array.from({ length: classes }, () => [0, 0]);
    const gradB = new Array<number>(classes).fill(0);
    for (let i = 0; i < n; i++) {
      const chances = softmax(W.map((w, k) => w[0] * rows[i][0] + w[1] * rows[i][1] + b[k]));
      for (let k = 0; k < classes; k++) {
        const error = chances[k] - (points[i].label === k ? 1 : 0); // predicted chance minus the right answer (1 for the right class, else 0)
        gradW[k][0] += error * rows[i][0];
        gradW[k][1] += error * rows[i][1];
        gradB[k] += error;
      }
    }
    for (let k = 0; k < classes; k++) {
      W[k][0] -= (rate * gradW[k][0]) / n;
      W[k][1] -= (rate * gradW[k][1]) / n;
      b[k] -= (rate * gradB[k]) / n;
    }
    history.push(snapshot());
  }
  return { history, losses: history.map((model) => crossEntropy(points, model)) };
}
