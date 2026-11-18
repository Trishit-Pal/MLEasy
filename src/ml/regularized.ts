// Linear regression with a penalty on big weights: ridge, lasso and elastic net.
// The numbers follow scikit-learn (Ridge, Lasso, ElasticNet after a StandardScaler), see tests/ml/regularized.test.ts:
//   ridge:        sum of squared errors + alpha * (sum of squared weights)
//   lasso:        (1 / 2n) * sum of squared errors + alpha * (sum of the sizes of the weights)
//   elastic net:  (1 / 2n) * sum of squared errors + alpha * mix * (sum of sizes) + 0.5 * alpha * (1 - mix) * (sum of squares)
// Every column is first scaled to mean 0 and spread 1, and the intercept is never penalised.

import { leastSquares } from './polynomial';

export type Penalty = 'none' | 'ridge' | 'lasso' | 'elastic';

export type RegularizedModel = {
  /** one weight for each (scaled) column */
  weights: number[];
  intercept: number;
  /** passes over the weights that lasso / elastic net needed; 0 for the exact methods */
  iterations: number;
  /** mean squared error on the rows the model was fitted to */
  trainLoss: number;
  /** the prediction for one row of the table (in the table's own units, not scaled) */
  predict(row: number[]): number;
};

const MAX_SWEEPS = 50_000;
const SETTLED = 1e-10;
/** "No penalty" still gets this tiny one, so there is always exactly one answer, also with more weights than rows. */
const TINY_PENALTY = 1e-10;

/** Pulls a number towards 0 by `amount`, and stops at 0. This is the step that lets lasso reach exactly 0. */
export function softThreshold(value: number, amount: number): number {
  if (value > amount) return value - amount;
  if (value < -amount) return value + amount;
  return 0;
}

/**
 * The table for a curve: one row for each input, with the columns t, t², ..., t^degree.
 * t is the input squeezed into -1..1 (using `range`, by default the smallest and largest input), which keeps the powers small.
 */
export function polynomialTable(inputs: number[], degree: number, range?: [number, number]): number[][] {
  const [low, high] = range ?? [Math.min(...inputs), Math.max(...inputs)];
  return inputs.map((x) => {
    const t = high === low ? 0 : (2 * (x - low)) / (high - low) - 1;
    return Array.from({ length: degree }, (_, k) => t ** (k + 1));
  });
}

const mean = (values: number[]) => values.reduce((sum, v) => sum + v, 0) / values.length;

/** Exact ridge on scaled columns: least squares with one extra row per weight that pulls it towards 0. */
function solveRidge(table: number[][], answers: number[], alpha: number): number[] {
  const columns = table[0].length;
  const extraRows = Array.from({ length: columns }, (_, j) => Array.from({ length: columns }, (_, k) => (j === k ? Math.sqrt(alpha) : 0)));
  return leastSquares([...table, ...extraRows], [...answers, ...new Array<number>(columns).fill(0)]);
}

/** Lasso and elastic net by coordinate descent: improve one weight at a time, again and again, until nothing moves. */
function solveByCoordinateDescent(table: number[][], answers: number[], alpha: number, mix: number, isUsed: boolean[]) {
  const n = table.length;
  const columns = table[0].length;
  const weights = new Array<number>(columns).fill(0);
  const residual = answers.slice(); // answer minus prediction, kept up to date
  let sweeps = 0;

  while (sweeps < MAX_SWEEPS) {
    sweeps++;
    let biggestMove = 0;
    for (let j = 0; j < columns; j++) {
      if (!isUsed[j]) continue;
      // how well column j explains what the other columns leave over
      let pull = 0;
      for (let i = 0; i < n; i++) pull += table[i][j] * (residual[i] + table[i][j] * weights[j]);
      const next = softThreshold(pull / n, alpha * mix) / (1 + alpha * (1 - mix)); // each scaled column has a mean square of 1
      const move = next - weights[j];
      if (move !== 0) {
        for (let i = 0; i < n; i++) residual[i] -= table[i][j] * move;
        weights[j] = next;
        biggestMove = Math.max(biggestMove, Math.abs(move));
      }
    }
    if (biggestMove < SETTLED) break;
  }
  return { weights, sweeps };
}

/**
 * Fits a linear model to the rows of `table` with the chosen penalty of strength `alpha`.
 * `mix` (elastic net only) is the share of the lasso part: 1 is pure lasso, 0 is close to ridge.
 */
export function fitRegularized(table: number[][], answers: number[], penalty: Penalty, alpha: number, mix = 0.5): RegularizedModel {
  const n = table.length;
  if (n === 0) return { weights: [], intercept: 0, iterations: 0, trainLoss: 0, predict: () => 0 };
  const columns = table[0].length;
  const strength = Number.isFinite(alpha) && alpha > 0 ? alpha : 0;

  // scale every column to mean 0 and spread 1; a column that never changes carries no information and is left out
  const means = Array.from({ length: columns }, (_, j) => mean(table.map((row) => row[j])));
  const spreads = means.map((m, j) => Math.sqrt(mean(table.map((row) => (row[j] - m) ** 2))));
  const isUsed = spreads.map((s) => s > 0);
  const scale = (row: number[]) => row.map((value, j) => (isUsed[j] ? (value - means[j]) / spreads[j] : 0));
  const scaled = table.map(scale);
  const intercept = mean(answers);
  const centred = answers.map((y) => y - intercept);

  let weights: number[];
  let iterations = 0;
  if (penalty === 'none' || strength === 0) weights = solveRidge(scaled, centred, TINY_PENALTY);
  else if (penalty === 'ridge') weights = solveRidge(scaled, centred, strength);
  else {
    const share = penalty === 'lasso' ? 1 : Math.min(1, Math.max(0, mix));
    ({ weights, sweeps: iterations } = solveByCoordinateDescent(scaled, centred, strength, share, isUsed));
  }
  weights = weights.map((w, j) => (isUsed[j] ? w : 0));

  const predict = (row: number[]) => scale(row).reduce((sum, value, j) => sum + value * weights[j], intercept);
  const trainLoss = mean(table.map((row, i) => (predict(row) - answers[i]) ** 2));
  return { weights, intercept, iterations, trainLoss, predict };
}
