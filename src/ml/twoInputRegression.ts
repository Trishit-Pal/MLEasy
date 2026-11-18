// Linear regression with two inputs:  prediction = w1 * x1 + w2 * x2 + b.
// To draw its loss on a flat map we need only two numbers, so the intercept b is always
// set to its best value for the given weights. (That is the same as first subtracting the
// average from x1, x2 and y, which is what the code does.)

import type { Vec2 } from './surfaces';

export type TwoInputProblem = {
  /** mean squared error for the weights (w1, w2) = (x, y) */
  f(w: Vec2): number;
  /** the gradient of that loss */
  grad(w: Vec2): Vec2;
  /** the weights with the smallest loss */
  best: Vec2;
  bestLoss: number;
  /** how strongly the loss curves in its steepest direction, and in its flattest direction */
  steepest: number;
  flattest: number;
};

function centre(values: number[]): number[] {
  const mean = values.reduce((sum, v) => sum + v, 0) / values.length;
  return values.map((v) => v - mean);
}

const meanProduct = (a: number[], b: number[]) => a.reduce((sum, v, i) => sum + v * b[i], 0) / a.length;

export function twoInputProblem(x1: number[], x2: number[], y: number[]): TwoInputProblem {
  const c1 = centre(x1);
  const c2 = centre(x2);
  const cy = centre(y);

  // loss(w) = yy - 2 (w1*r1 + w2*r2) + (a*w1^2 + 2*m*w1*w2 + d*w2^2): six averages describe it completely
  const a = meanProduct(c1, c1);
  const m = meanProduct(c1, c2);
  const d = meanProduct(c2, c2);
  const r1 = meanProduct(c1, cy);
  const r2 = meanProduct(c2, cy);
  const yy = meanProduct(cy, cy);

  const f = (w: Vec2) => yy - 2 * (w.x * r1 + w.y * r2) + a * w.x * w.x + 2 * m * w.x * w.y + d * w.y * w.y;
  const grad = (w: Vec2) => ({ x: 2 * (a * w.x + m * w.y - r1), y: 2 * (m * w.x + d * w.y - r2) });

  // best weights: solve the two equations "gradient = 0"
  const determinant = a * d - m * m;
  const best = determinant === 0 ? { x: 0, y: 0 } : { x: (d * r1 - m * r2) / determinant, y: (a * r2 - m * r1) / determinant };

  // curvature in the two main directions (the eigenvalues of the matrix 2 * [[a, m], [m, d]])
  const middle = a + d;
  const spread = Math.sqrt(Math.max(0, (a - d) * (a - d) + 4 * m * m));
  return { f, grad, best, bestLoss: f(best), steepest: middle + spread, flattest: middle - spread };
}
