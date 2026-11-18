import { describe, expect, test } from 'vitest';
import { HOURS_SCORE } from '../../src/ml/datasets';
import { fitExact, runGradientDescent } from '../../src/ml/linearRegression';
import { standardize } from '../../src/ml/scaling';
import { runSgd } from '../../src/ml/sgd';

const points = standardize(HOURS_SCORE)!.points;
const n = points.length;

describe('stochastic and mini-batch gradient descent', () => {
  test('a batch of all the points is plain gradient descent', () => {
    const sgd = runSgd(points, { learningRate: 0.1, updates: 40, batchSize: n, seed: 1 });
    const gd = runGradientDescent(points, { learningRate: 0.1, steps: 40 });
    expect(sgd.history).toHaveLength(41);
    sgd.history.forEach((line, i) => {
      expect(line.w).toBeCloseTo(gd.history[i].w, 12);
      expect(line.b).toBeCloseTo(gd.history[i].b, 12);
    });
  });

  test('a batch bigger than the data is treated as all the points', () => {
    const big = runSgd(points, { learningRate: 0.1, updates: 10, batchSize: 999, seed: 1 });
    const all = runSgd(points, { learningRate: 0.1, updates: 10, batchSize: n, seed: 1 });
    expect(big.history).toEqual(all.history);
  });

  test('one point at a time still ends near the best line', () => {
    const run = runSgd(points, { learningRate: 0.02, updates: 500, batchSize: 1, seed: 3 });
    const best = fitExact(points)!;
    const last = run.history[run.history.length - 1];
    expect(Math.abs(last.w - best.w)).toBeLessThan(0.5);
    expect(Math.abs(last.b - best.b)).toBeLessThan(0.5);
    expect(run.diverged).toBe(false);
  });

  test('one point at a time wobbles: the loss sometimes goes up', () => {
    const run = runSgd(points, { learningRate: 0.05, updates: 300, batchSize: 1, seed: 3 });
    const rises = run.losses.filter((loss, i) => i > 0 && loss > run.losses[i - 1]).length;
    expect(rises).toBeGreaterThan(10);
  });

  test('the same seed gives the same run, a different seed a different one', () => {
    const opts = { learningRate: 0.05, updates: 60, batchSize: 4 };
    expect(runSgd(points, { ...opts, seed: 5 }).history).toEqual(runSgd(points, { ...opts, seed: 5 }).history);
    expect(runSgd(points, { ...opts, seed: 5 }).history).not.toEqual(runSgd(points, { ...opts, seed: 6 }).history);
  });

  test('stores the start plus one line per update, and the loss of all the points for each', () => {
    const run = runSgd(points, { learningRate: 0.05, updates: 25, batchSize: 4, seed: 2 });
    expect(run.history).toHaveLength(26);
    expect(run.losses).toHaveLength(26);
    expect(run.history[0]).toEqual({ w: 0, b: 0 });
  });

  test('a batch size below 1 is treated as 1', () => {
    const zero = runSgd(points, { learningRate: 0.05, updates: 10, batchSize: 0, seed: 2 });
    const one = runSgd(points, { learningRate: 0.05, updates: 10, batchSize: 1, seed: 2 });
    expect(zero.history).toEqual(one.history);
  });

  test('a learning rate that is too big stops the run with only finite numbers', () => {
    const run = runSgd(points, { learningRate: 5, updates: 200, batchSize: 2, seed: 2 });
    expect(run.diverged).toBe(true);
    expect(run.history.every((line) => Number.isFinite(line.w) && Number.isFinite(line.b))).toBe(true);
    expect(run.losses.every(Number.isFinite)).toBe(true);
  });

  test('a run that ends worse than it started is flagged, even below the hard limit', () => {
    const run = runSgd(points, { learningRate: 1.05, updates: 20, batchSize: n, seed: 2 });
    expect(run.history).toHaveLength(21); // not cut short
    expect(run.losses[20]).toBeGreaterThan(run.losses[0]);
    expect(run.diverged).toBe(true);
  });

  test('no points gives just the start', () => {
    const run = runSgd([], { learningRate: 0.05, updates: 10, batchSize: 1, seed: 2 });
    expect(run.history).toEqual([{ w: 0, b: 0 }]);
  });
});
