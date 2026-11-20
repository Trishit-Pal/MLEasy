// Fitting a curve (a polynomial) to points:  y = c0 + c1*t + c2*t^2 + ... + cd*t^d
// where t is x squeezed into the range -1..1 (this keeps the numbers small and the maths stable).
// Tested against NumPy's polyfit and scikit-learn's Ridge (tests/ml/polynomial.test.ts).

import type { Point } from './linearRegression';

export type PolyModel = {
  /** c0, c1, ..., cd for the squeezed input t */
  coefficients: number[];
  xMin: number;
  xMax: number;
  /** the degree really used: never more than (number of different x values - 1) */
  degree: number;
};

function squeeze(x: number, xMin: number, xMax: number): number {
  return xMax === xMin ? 0 : (2 * (x - xMin)) / (xMax - xMin) - 1;
}

/**
 * Least squares: the x that makes A x as close to b as possible.
 * Uses Householder reflections (QR), which stays accurate where the textbook
 * "normal equations" lose most of their digits.
 */
export function leastSquares(matrix: number[][], rhs: number[]): number[] {
  const rows = matrix.length;
  const cols = matrix[0].length;
  const a = matrix.map((row) => row.slice());
  const y = rhs.slice();

  for (let k = 0; k < cols; k++) {
    let norm = 0;
    for (let i = k; i < rows; i++) norm += a[i][k] ** 2;
    norm = Math.sqrt(norm);
    if (norm === 0) continue;

    const v = new Array<number>(rows).fill(0);
    v[k] = a[k][k] + (a[k][k] > 0 ? norm : -norm);
    for (let i = k + 1; i < rows; i++) v[i] = a[i][k];
    let vSquared = 0;
    for (let i = k; i < rows; i++) vSquared += v[i] ** 2;
    if (vSquared === 0) continue;

    for (let j = k; j < cols; j++) {
      let dot = 0;
      for (let i = k; i < rows; i++) dot += v[i] * a[i][j];
      const factor = (2 * dot) / vSquared;
      for (let i = k; i < rows; i++) a[i][j] -= factor * v[i];
    }
    let dot = 0;
    for (let i = k; i < rows; i++) dot += v[i] * y[i];
    const factor = (2 * dot) / vSquared;
    for (let i = k; i < rows; i++) y[i] -= factor * v[i];
  }

  const solution = new Array<number>(cols).fill(0);
  for (let k = cols - 1; k >= 0; k--) {
    let sum = y[k];
    for (let j = k + 1; j < cols; j++) sum -= a[k][j] * solution[j];
    solution[k] = a[k][k] === 0 ? 0 : sum / a[k][k];
  }
  return solution;
}

/**
 * Fits a polynomial of the given degree. `ridge` (0 or more) is a penalty on big
 * coefficients: bigger means a smoother, flatter curve. The constant c0 is not penalised.
 * The degree is cut down to (number of different x values - 1), because more than that has no single answer.
 * Returns null when there are no points.
 */
export function polyFit(points: Point[], degree: number, ridge = 0): PolyModel | null {
  const n = points.length;
  if (n === 0) return null;

  const xMin = Math.min(...points.map((p) => p.x));
  const xMax = Math.max(...points.map((p) => p.x));
  const wanted = Number.isFinite(degree) ? Math.max(0, Math.round(degree)) : 0;
  // points that share an x cannot be told apart by the curve, so only the different x values count
  const differentX = new Set(points.map((p) => p.x)).size;
  const used = Math.min(wanted, differentX - 1);

  const matrix = points.map((p) => {
    const t = squeeze(p.x, xMin, xMax);
    return Array.from({ length: used + 1 }, (_, power) => t ** power);
  });
  const rhs = points.map((p) => p.y);

  if (ridge > 0) {
    // extra rows that pull every coefficient except c0 towards 0
    for (let power = 1; power <= used; power++) {
      const row = new Array<number>(used + 1).fill(0);
      row[power] = Math.sqrt(ridge);
      matrix.push(row);
      rhs.push(0);
    }
  }
  return { coefficients: leastSquares(matrix, rhs), xMin, xMax, degree: used };
}

/** The curve's value at x. */
export function polyPredict(model: PolyModel, x: number): number {
  const t = squeeze(x, model.xMin, model.xMax);
  let value = 0;
  for (let power = model.coefficients.length - 1; power >= 0; power--) value = value * t + model.coefficients[power];
  return value;
}

/** Mean squared error of the curve on some points (0 when there are no points). */
export function polyLoss(model: PolyModel, points: Point[]): number {
  if (points.length === 0) return 0;
  let total = 0;
  for (const p of points) total += (polyPredict(model, p.x) - p.y) ** 2;
  return total / points.length;
}

/**
 * The same curve written for the real x:  y = a0 + a1*x + a2*x^2 + ...  (a0 first).
 * The model itself works with the squeezed input t = scale*x + shift, so every power of t is multiplied out.
 * Good for showing the formula of a low degree; for a high degree these numbers get huge and lose accuracy.
 */
export function plainCoefficients(model: PolyModel): number[] {
  const width = model.xMax - model.xMin;
  if (width === 0) return [model.coefficients[0]];
  const scale = 2 / width;
  const shift = -(model.xMax + model.xMin) / width;

  const plain = new Array<number>(model.coefficients.length).fill(0);
  let power = [1]; // the coefficients of t^k, written for x; starts with t^0 = 1
  model.coefficients.forEach((c, k) => {
    power.forEach((value, i) => (plain[i] += c * value));
    if (k === model.coefficients.length - 1) return;
    const next = new Array<number>(power.length + 1).fill(0);
    power.forEach((value, i) => {
      next[i] += value * shift;
      next[i + 1] += value * scale;
    });
    power = next;
  });
  return plain;
}
