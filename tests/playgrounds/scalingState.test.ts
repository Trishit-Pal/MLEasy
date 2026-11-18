import { describe, expect, test } from 'vitest';
import fixture from '../fixtures/scaling.json';
import { plainNumber } from '../../src/components/plot/format';
import { minMaxScale, standardScale } from '../../src/ml/scaling';
import { twoInputProblem } from '../../src/ml/twoInputRegression';
import { AGE, INITIAL, SALARY, SPEND, reduce, view, type Action, type ScalingMode, type State } from '../../src/playgrounds/scalingState';

function after(...actions: Action[]): State {
  return actions.reduce(reduce, INITIAL);
}
const MODES: ScalingMode[] = ['none', 'minmax', 'standard'];

describe('the two scalers agree with scikit-learn', () => {
  test('min-max scaling puts the smallest value at 0 and the largest at 1', () => {
    const age = minMaxScale(AGE);
    const salary = minMaxScale(SALARY);
    expect(age[0]).toBeCloseTo(fixture.minmax.firstRow[0], 12);
    expect(salary[0]).toBeCloseTo(fixture.minmax.firstRow[1], 12);
    expect(Math.min(...age)).toBe(0);
    expect(Math.max(...age)).toBe(1);
  });

  test('standard scaling gives mean 0 and spread 1', () => {
    const age = standardScale(AGE);
    const salary = standardScale(SALARY);
    expect(age[0]).toBeCloseTo(fixture.standard.firstRow[0], 12);
    expect(salary[0]).toBeCloseTo(fixture.standard.firstRow[1], 12);
    const mean = age.reduce((sum, v) => sum + v, 0) / age.length;
    expect(mean).toBeCloseTo(0, 12);
  });

  test('a column where every value is the same becomes all zeros, not NaN', () => {
    expect(minMaxScale([5, 5, 5])).toEqual([0, 0, 0]);
    expect(standardScale([5, 5, 5])).toEqual([0, 0, 0]);
    expect(minMaxScale([])).toEqual([]);
  });
});

describe('linear regression with two inputs agrees with scikit-learn', () => {
  test.each(MODES)('%s: best weights, best loss and the steepness of the loss surface', (mode) => {
    const expected = fixture[mode];
    const scale = mode === 'none' ? (v: number[]) => v : mode === 'minmax' ? minMaxScale : standardScale;
    const problem = twoInputProblem(scale(AGE), scale(SALARY), SPEND);
    expect(problem.best.x / expected.weights[0]).toBeCloseTo(1, 6);
    expect(problem.best.y / expected.weights[1]).toBeCloseTo(1, 6);
    expect(problem.bestLoss / expected.bestLoss).toBeCloseTo(1, 6);
    expect(problem.steepest / expected.steepest).toBeCloseTo(1, 6);
    expect(problem.flattest / expected.flattest).toBeCloseTo(1, 5);
  });

  test('the gradient is zero at the best weights and matches a numerical slope elsewhere', () => {
    const problem = twoInputProblem(standardScale(AGE), standardScale(SALARY), SPEND);
    const atBest = problem.grad(problem.best);
    expect(Math.abs(atBest.x)).toBeLessThan(1e-6);
    expect(Math.abs(atBest.y)).toBeLessThan(1e-6);
    const w = { x: 100, y: -50 };
    const h = 1e-4;
    const slope = (problem.f({ x: w.x + h, y: w.y }) - problem.f({ x: w.x - h, y: w.y })) / (2 * h);
    expect(problem.grad(w).x).toBeCloseTo(slope, 3);
  });
});

describe('the playground', () => {
  test('without scaling, the salary numbers are thousands of times bigger than the age numbers', () => {
    const v = view(INITIAL);
    expect(INITIAL.mode).toBe('none');
    expect(v.features.map((f) => f.name)).toEqual(['Age', 'Salary']);
    expect(v.features[1].max / v.features[0].max).toBeGreaterThan(1000);
  });

  test('without scaling, the loss surface is millions of times steeper one way than the other, and the walk gets stuck', () => {
    const v = view(INITIAL);
    expect(v.steepnessRatio).toBeGreaterThan(1e6);
    expect(v.lossNow).toBeGreaterThan(2 * v.bestLoss);
    expect(v.reached).toBe(false);
    // the weight for age should become about 50.8, but after 100 steps it has hardly left 0
    const end = v.path[v.path.length - 1];
    expect(v.best.x).toBeCloseTo(50.8, 1);
    expect(end.x).toBeLessThan(0.01);
  });

  test.each(['minmax', 'standard'] as const)('with %s scaling the surface is only about 10 times steeper one way, and the walk arrives', (mode) => {
    const v = view(after({ type: 'setMode', mode }));
    expect(v.steepnessRatio).toBeGreaterThan(5);
    expect(v.steepnessRatio).toBeLessThan(15);
    expect(v.lossNow / v.bestLoss).toBeLessThan(1.01);
    expect(v.reached).toBe(true);
  });

  test('scaling changes the numbers on the axes but not the picture of the points', () => {
    const raw = view(INITIAL).points;
    const scaled = view(after({ type: 'setMode', mode: 'standard' })).points;
    const order = (points: { x: number }[]) => points.map((p, i) => [p.x, i]).sort((a, b) => a[0] - b[0]).map((pair) => pair[1]);
    expect(order(scaled)).toEqual(order(raw)); // the same person is still the youngest, and so on
    expect(scaled.every((p) => Math.abs(p.x) < 4 && Math.abs(p.y) < 4)).toBe(true);
  });

  test('the best possible loss is the same for every kind of scaling', () => {
    const losses = MODES.map((mode) => view(after({ type: 'setMode', mode })).bestLoss);
    expect(losses[1] / losses[0]).toBeCloseTo(1, 6);
    expect(losses[2] / losses[0]).toBeCloseTo(1, 6);
  });

  test('everything that is drawn or printed is a finite number, in every mode', () => {
    for (const mode of MODES) {
      const v = view(after({ type: 'setMode', mode }));
      expect(v.path.every((p) => Number.isFinite(p.x) && Number.isFinite(p.y))).toBe(true);
      expect(v.map.values.flat().every(Number.isFinite)).toBe(true);
      expect([v.learningRate, v.lossNow, v.bestLoss, v.steepnessRatio].every(Number.isFinite)).toBe(true);
      expect(v.path).toHaveLength(INITIAL.steps + 1);
    }
  });

  test('stepping back shortens the path; a new number of steps shows the end', () => {
    expect(view(after({ type: 'setStepIndex', i: 4 })).path).toHaveLength(5);
    const state = after({ type: 'setStepIndex', i: 4 }, { type: 'setSteps', steps: 50 });
    expect(state.stepIndex).toBe(50);
  });

  test('reset brings back the first state', () => {
    expect(reduce(after({ type: 'setMode', mode: 'standard' }, { type: 'setSteps', steps: 30 }), { type: 'reset' })).toEqual(INITIAL);
  });
});

describe('writing very small numbers in full', () => {
  test('a tiny learning rate is written with all its zeros, not in "e" notation', () => {
    expect(plainNumber(1.2187e-9)).toBe('0.0000000012');
    expect(plainNumber(0.2756)).toBe('0.28');
    expect(plainNumber(3.8)).toBe('3.8');
    expect(plainNumber(0)).toBe('0');
    expect(plainNumber(0.0001)).toBe('0.0001'); // no zeros left hanging at the end
    expect(plainNumber(0.0003)).toBe('0.0003');
    expect(plainNumber(NaN)).toBe('—');
  });
});

describe('the weight map shows the whole walk', () => {
  test.each(MODES.flatMap((mode) => [100, 500].map((steps) => [mode, steps] as const)))('%s scaling, %i steps: every point of the path is inside the axes', (mode, steps) => {
    const v = view(after({ type: 'setMode', mode }, { type: 'setSteps', steps }));
    expect(v.path.length).toBeGreaterThan(1);
    for (const p of v.path) {
      expect(p.x >= v.wDomain[0] && p.x <= v.wDomain[1], `age weight ${p.x}`).toBe(true);
      expect(p.y >= v.w2Domain[0] && p.y <= v.w2Domain[1], `salary weight ${p.y}`).toBe(true);
    }
    expect(v.best.x > v.wDomain[0] && v.best.x < v.wDomain[1]).toBe(true);
    expect(v.best.y > v.w2Domain[0] && v.best.y < v.w2Domain[1]).toBe(true);
  });

  test('the axes do not move while the playback runs', () => {
    const state = after({ type: 'setMode', mode: 'none' });
    expect(view(reduce(state, { type: 'setStepIndex', i: 0 })).w2Domain).toEqual(view(state).w2Domain);
  });
});
