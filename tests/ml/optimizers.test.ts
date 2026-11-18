import { describe, expect, test } from 'vitest';
import fixture from '../fixtures/optimizers.json';
import { DEFAULT_HYPER, learningRateAt, runOptimizer, type Hyper, type OptimizerId, type ScheduleId } from '../../src/ml/optimizers';
import { SURFACES } from '../../src/ml/surfaces';

const valley = SURFACES.valley;
const hyper: Hyper = fixture.hyper;
const OPTIMIZERS: OptimizerId[] = ['gd', 'momentum', 'nesterov', 'adagrad', 'rmsprop', 'adam'];

describe('each optimizer takes the same steps as NumPy and PyTorch', () => {
  test.each(OPTIMIZERS)('%s after 1, 2 and 50 steps on the valley', (id) => {
    const run = runOptimizer(id, valley.grad, valley.f, fixture.start, hyper, 50);
    for (const step of [1, 2, 50] as const) {
      const expected = fixture.runs[id][String(step) as '1' | '2' | '50'];
      expect(run.path[step].x).toBeCloseTo(expected.x, 9);
      expect(run.path[step].y).toBeCloseTo(expected.y, 9);
    }
  });
});

describe('a run', () => {
  test('stores the start plus one position per step, with its value', () => {
    const run = runOptimizer('gd', valley.grad, valley.f, valley.start, DEFAULT_HYPER, 30);
    expect(run.path).toHaveLength(31);
    expect(run.values).toHaveLength(31);
    expect(run.path[0]).toEqual(valley.start);
    expect(run.values[0]).toBe(valley.f(valley.start));
    expect(run.diverged).toBe(false);
  });

  test('zero steps gives just the start', () => {
    const run = runOptimizer('adam', valley.grad, valley.f, valley.start, DEFAULT_HYPER, 0);
    expect(run.path).toEqual([valley.start]);
  });

  test.each(OPTIMIZERS)('%s gets close to the bottom of the bowl', (id) => {
    const bowl = SURFACES.bowl;
    const run = runOptimizer(id, bowl.grad, bowl.f, bowl.start, { ...DEFAULT_HYPER, learningRate: 0.3 }, 500);
    expect(run.diverged).toBe(false);
    expect(run.values[0]).toBe(25);
    expect(run.values[run.values.length - 1]).toBeLessThan(0.5); // adaptive methods keep wobbling a little around the bottom
  });

  test('a learning rate that is too big stops the run and keeps only finite numbers (Review Focus 1)', () => {
    const run = runOptimizer('momentum', valley.grad, valley.f, valley.start, { ...DEFAULT_HYPER, learningRate: 0.5, momentum: 0.99 }, 500);
    expect(run.diverged).toBe(true);
    expect(run.path.length).toBeLessThan(501);
    expect(run.path.length).toBe(run.values.length);
    expect(run.path.every((p) => Number.isFinite(p.x) && Number.isFinite(p.y))).toBe(true);
    expect(run.values.every(Number.isFinite)).toBe(true);
  });

  test('a run that ends higher than it started is flagged, even below the hard limit', () => {
    const run = runOptimizer('gd', valley.grad, valley.f, valley.start, { ...DEFAULT_HYPER, learningRate: 0.11 }, 10);
    expect(run.path).toHaveLength(11); // not cut short
    expect(run.values[10]).toBeGreaterThan(run.values[0]);
    expect(run.diverged).toBe(true);
  });

  test('starting exactly at the bottom stays there (Review Focus 2)', () => {
    const bowl = SURFACES.bowl;
    for (const id of OPTIMIZERS) {
      const run = runOptimizer(id, bowl.grad, bowl.f, { x: 0, y: 0 }, DEFAULT_HYPER, 20);
      expect(run.diverged).toBe(false);
      expect(run.path.every((p) => p.x === 0 && p.y === 0)).toBe(true);
    }
  });
});

describe('surfaces', () => {
  test.each(Object.values(SURFACES))('$id: the gradient formula matches a numerical slope', (surface) => {
    const h = 1e-6;
    for (const p of [surface.start, { x: 0.3, y: -0.7 }, { x: -1.1, y: 0.4 }]) {
      const g = surface.grad(p);
      const dx = (surface.f({ x: p.x + h, y: p.y }) - surface.f({ x: p.x - h, y: p.y })) / (2 * h);
      const dy = (surface.f({ x: p.x, y: p.y + h }) - surface.f({ x: p.x, y: p.y - h })) / (2 * h);
      expect(g.x).toBeCloseTo(dx, 4);
      expect(g.y).toBeCloseTo(dy, 4);
    }
  });

  test.each(Object.values(SURFACES))('$id: the start is inside the graph and values are never negative', (surface) => {
    expect(surface.start.x).toBeGreaterThan(surface.xDomain[0]);
    expect(surface.start.x).toBeLessThan(surface.xDomain[1]);
    expect(surface.start.y).toBeGreaterThan(surface.yDomain[0]);
    expect(surface.start.y).toBeLessThan(surface.yDomain[1]);
    for (let i = 0; i <= 10; i++) {
      for (let j = 0; j <= 10; j++) {
        const x = surface.xDomain[0] + ((surface.xDomain[1] - surface.xDomain[0]) * i) / 10;
        const y = surface.yDomain[0] + ((surface.yDomain[1] - surface.yDomain[0]) * j) / 10;
        expect(surface.f({ x, y })).toBeGreaterThanOrEqual(0);
      }
    }
  });
});

describe('learning rate schedules', () => {
  const { base, totalSteps, at } = fixture.schedule;
  const SCHEDULES: ScheduleId[] = ['constant', 'step', 'exponential', 'cosine'];

  test.each(SCHEDULES)('%s matches the reference at steps 0, 10, 50 and 99', (schedule) => {
    for (const step of [0, 10, 50, 99] as const) {
      expect(learningRateAt(schedule, base, step, totalSteps)).toBeCloseTo(at[String(step) as '0' | '10' | '50' | '99'][schedule], 12);
    }
  });

  test('every schedule starts at the base learning rate and never goes above it or below zero', () => {
    for (const schedule of SCHEDULES) {
      expect(learningRateAt(schedule, base, 0, totalSteps)).toBe(base);
      for (let step = 0; step < totalSteps; step++) {
        const rate = learningRateAt(schedule, base, step, totalSteps);
        expect(rate).toBeLessThanOrEqual(base);
        expect(rate).toBeGreaterThanOrEqual(0);
      }
    }
  });

  test('a run of fewer than 4 steps does not divide by zero', () => {
    expect(Number.isFinite(learningRateAt('step', base, 1, 2))).toBe(true);
    expect(Number.isFinite(learningRateAt('cosine', base, 0, 0))).toBe(true);
  });

  test('a schedule changes the path of a run', () => {
    const constant = runOptimizer('gd', valley.grad, valley.f, valley.start, DEFAULT_HYPER, 40, 'constant');
    const cosine = runOptimizer('gd', valley.grad, valley.f, valley.start, DEFAULT_HYPER, 40, 'cosine');
    expect(cosine.path[40]).not.toEqual(constant.path[40]);
    expect(cosine.path[1]).toEqual(constant.path[1]); // the first step uses the base rate in both
  });
});

describe('step decay halves the learning rate at most 3 times, whatever the number of steps', () => {
  test('for every run length from 1 to 500 the last rate is never below one eighth of the first', () => {
    for (let total = 1; total <= 500; total++) {
      expect(learningRateAt('step', 1, total - 1, total), `total ${total}`).toBeGreaterThanOrEqual(0.125);
    }
  });

  test('a run of 100 steps halves after each quarter', () => {
    expect([0, 24, 25, 50, 75, 99].map((step) => learningRateAt('step', 1, step, 100))).toEqual([1, 1, 0.5, 0.25, 0.125, 0.125]);
  });

  test('a run of 50 steps halves at steps 13, 25 and 38 and not a fourth time', () => {
    const rates = Array.from({ length: 50 }, (_, step) => learningRateAt('step', 1, step, 50));
    expect(rates.filter((rate, step) => step > 0 && rate < rates[step - 1])).toHaveLength(3);
  });
});
