import { describe, expect, test } from 'vitest';
import fixture from '../fixtures/linear-regression.json';
import { HOURS_SCORE, generate } from '../../src/ml/datasets';
import {
  DIVERGE_FACTOR,
  dataProblem,
  fitExact,
  gradient,
  lossGrid,
  mse,
  runGradientDescent,
  type Point,
} from '../../src/ml/linearRegression';

const START = { w: 0, b: 0 };

describe('exact fit agrees with scikit-learn', () => {
  test('slope and intercept match LinearRegression', () => {
    const line = fitExact(HOURS_SCORE);
    expect(line).not.toBeNull();
    expect(line!.w).toBeCloseTo(fixture.exact.w, 9);
    expect(line!.b).toBeCloseTo(fixture.exact.b, 9);
  });

  test('mean squared error of the best line matches', () => {
    expect(mse(HOURS_SCORE, fixture.exact)).toBeCloseTo(fixture.exact.mse, 9);
  });
});

describe('gradient', () => {
  test('matches the NumPy gradient at the starting line', () => {
    const g = gradient(HOURS_SCORE, START);
    expect(g.dw).toBeCloseTo(fixture.gradAtZero.dw, 9);
    expect(g.db).toBeCloseTo(fixture.gradAtZero.db, 9);
  });
});

describe('gradient descent', () => {
  test('reaches the scikit-learn answer after 2000 steps', () => {
    const run = runGradientDescent(HOURS_SCORE, { learningRate: fixture.gd.learningRate, steps: fixture.gd.steps });
    const last = run.history[run.history.length - 1];
    expect(Math.abs(last.w - fixture.exact.w)).toBeLessThan(1e-3);
    expect(Math.abs(last.b - fixture.exact.b)).toBeLessThan(1e-3);
    expect(run.diverged).toBe(false);
  });

  test('stores the start plus one line per step', () => {
    const run = runGradientDescent(HOURS_SCORE, { learningRate: 0.05, steps: 2000 });
    expect(run.history).toHaveLength(2001);
    expect(run.losses).toHaveLength(2001);
    expect(run.history[0]).toEqual(START);
    expect(run.losses[0]).toBeCloseTo(mse(HOURS_SCORE, START), 9);
  });

  test('the loss never goes up with a sensible learning rate', () => {
    const run = runGradientDescent(HOURS_SCORE, { learningRate: 0.05, steps: 300 });
    for (let i = 1; i < run.losses.length; i++) expect(run.losses[i]).toBeLessThanOrEqual(run.losses[i - 1]);
  });

  test('starts from the given line', () => {
    const run = runGradientDescent(HOURS_SCORE, { learningRate: 0.05, steps: 1, start: { w: 3, b: -2 } });
    expect(run.history[0]).toEqual({ w: 3, b: -2 });
  });

  test('stops and reports when the learning rate is too big', () => {
    const run = runGradientDescent(HOURS_SCORE, { learningRate: 1, steps: 500 });
    expect(run.diverged).toBe(true);
    expect(run.history.length).toBeLessThan(501);
    expect(run.history.length).toBe(run.losses.length);
    for (const line of run.history) {
      expect(Number.isFinite(line.w)).toBe(true);
      expect(Number.isFinite(line.b)).toBe(true);
    }
    expect(run.losses.every(Number.isFinite)).toBe(true);
  });
});

describe('stopping a run that is blowing up', () => {
  test('stops soon after the loss climbs far above where it started, so no wild line is kept', () => {
    const run = runGradientDescent(HOURS_SCORE, { learningRate: 0.15, steps: 500 });
    expect(run.diverged).toBe(true);
    const limit = DIVERGE_FACTOR * (run.losses[0] + 1);
    expect(Math.max(...run.losses)).toBeLessThanOrEqual(limit);
  });

  // Review finding: these rates are unstable, but the loss had not yet passed the hard limit, so nothing was flagged.
  test.each([
    [0.089, 200],
    [0.1, 8],
    [0.15, 2],
  ])('learning rate %d for %d steps ends worse than it started, so it is flagged', (learningRate, steps) => {
    const run = runGradientDescent(HOURS_SCORE, { learningRate, steps });
    expect(run.losses[run.losses.length - 1]).toBeGreaterThan(run.losses[0]);
    expect(run.diverged).toBe(true);
  });

  test('a slow but steady run is not flagged', () => {
    expect(runGradientDescent(HOURS_SCORE, { learningRate: 0.001, steps: 3 }).diverged).toBe(false);
  });

  test('a run that starts at the best line is not stopped', () => {
    const run = runGradientDescent(HOURS_SCORE, { learningRate: 0.05, steps: 50, start: fixture.exact });
    expect(run.diverged).toBe(false);
    expect(run.history).toHaveLength(51);
  });
});

describe('data that cannot be fitted', () => {
  const cases: [string, Point[], ReturnType<typeof dataProblem>][] = [
    ['no points', [], 'empty'],
    ['one point', [{ x: 1, y: 2 }], 'one-point'],
    ['two points with the same x', [{ x: 1, y: 1 }, { x: 1, y: 5 }], 'same-x'],
    ['two identical points', [{ x: 2, y: 3 }, { x: 2, y: 3 }], 'same-x'],
  ];

  test.each(cases)('%s is reported', (_name, points, problem) => {
    expect(dataProblem(points)).toBe(problem);
    expect(fitExact(points)).toBeNull();
  });

  test('normal data has no problem', () => {
    expect(dataProblem(HOURS_SCORE)).toBeNull();
  });
});

describe('loss grid for the 3D graph', () => {
  test('has one row per b value and one column per w value', () => {
    const points = [{ x: 1, y: 3 }, { x: 2, y: 5 }, { x: 3, y: 6 }];
    const z = lossGrid(points, [0, 1], [0, 1, 2]);
    expect(z).toHaveLength(3);
    expect(z.every((row) => row.length === 2)).toBe(true);
    expect(z[2][1]).toBe(mse(points, { w: 1, b: 2 }));
    expect(z[1][1]).toBeCloseTo(3, 12); // the worked example on the page: w = 1, b = 1 gives loss 3
  });
});

describe('made-up datasets', () => {
  test('the same seed gives the same data', () => {
    expect(generate('line', 30, 4, 7)).toEqual(generate('line', 30, 4, 7));
  });

  test('a different seed gives different data', () => {
    expect(generate('line', 30, 4, 7)).not.toEqual(generate('line', 30, 4, 8));
  });

  test.each(['line', 'outlier', 'curve', 'no-pattern'] as const)('%s has n finite points with x between 0.5 and 5', (id) => {
    const points = generate(id, 30, 4, 7);
    expect(points).toHaveLength(30);
    for (const p of points) {
      expect(p.x).toBeGreaterThanOrEqual(0.5);
      expect(p.x).toBeLessThanOrEqual(5);
      expect(Number.isFinite(p.y)).toBe(true);
    }
  });

  test('zero noise puts every point exactly on the line y = 10 + 8x', () => {
    for (const p of generate('line', 20, 0, 3)) expect(p.y).toBeCloseTo(10 + 8 * p.x, 12);
  });

  test('the outlier dataset has exactly one point far from the line', () => {
    const noise = 4;
    const far = generate('outlier', 30, noise, 7).filter((p) => Math.abs(p.y - (10 + 8 * p.x)) > 5 * noise);
    expect(far).toHaveLength(1);
  });

  test('the outlier is still there when noise is zero', () => {
    const far = generate('outlier', 30, 0, 7).filter((p) => Math.abs(p.y - (10 + 8 * p.x)) > 20);
    expect(far).toHaveLength(1);
  });
});
