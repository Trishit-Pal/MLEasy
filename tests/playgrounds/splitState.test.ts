import { describe, expect, test } from 'vitest';
import { HOURS_SCORE } from '../../src/ml/datasets';
import { fitExact, mse } from '../../src/ml/linearRegression';
import { INITIAL, POINT_COUNT, reduce, view, type Action, type State } from '../../src/playgrounds/splitState';

function after(...actions: Action[]): State {
  return actions.reduce(reduce, INITIAL);
}
const kfold: Action = { type: 'setMode', mode: 'kfold' };

describe('one split (hold-out)', () => {
  const v = view(INITIAL);

  test('30% of the 30 points are kept for testing', () => {
    expect(POINT_COUNT).toBe(30);
    expect(v.test).toHaveLength(9);
    expect(v.train).toHaveLength(21);
  });

  test('the line is fitted to the training points only', () => {
    const expected = fitExact(v.train)!;
    expect(v.line).toEqual(expected);
    expect(v.trainLoss).toBeCloseTo(mse(v.train, expected), 12);
    expect(v.testLoss).toBeCloseTo(mse(v.test, expected), 12);
  });

  test('"shuffle again" gives other test points and another test loss', () => {
    const again = view(after({ type: 'shuffle' }));
    expect(again.test).not.toEqual(v.test);
    expect(again.testLoss).not.toBe(v.testLoss);
  });

  test('the share slider changes how many points are tested', () => {
    expect(view(after({ type: 'setTestShare', testShare: 0.5 })).test).toHaveLength(15);
    expect(view(after({ type: 'setTestShare', testShare: 0.1 })).test).toHaveLength(3);
  });

  test('neither group is ever empty or too small to fit a line (Review Focus 4)', () => {
    for (const testShare of [0, 0.01, 0.99, 1, 5, -1, NaN]) {
      const w = view(after({ type: 'setTestShare', testShare }));
      expect(w.test.length).toBeGreaterThanOrEqual(1);
      expect(w.train.length).toBeGreaterThanOrEqual(2);
      expect(w.line).not.toBeNull();
      expect(Number.isFinite(w.trainLoss!)).toBe(true);
      expect(Number.isFinite(w.testLoss!)).toBe(true);
    }
  });

  test('there are no fold results in this mode', () => {
    expect(v.folds).toEqual([]);
    expect(v.averageTestLoss).toBeNull();
  });
});

describe('k folds (cross-validation)', () => {
  const v = view(after(kfold));

  test('5 folds of 6 points; every point is tested exactly once', () => {
    expect(v.folds).toHaveLength(5);
    expect(v.folds.every((fold) => fold.size === 6)).toBe(true);
    expect(v.test).toHaveLength(6);
    expect(v.train).toHaveLength(24);
  });

  test('each fold has the loss of a line fitted to the other folds', () => {
    for (const fold of v.folds) {
      expect(Number.isFinite(fold.testLoss)).toBe(true);
      expect(fold.testLoss).toBeGreaterThan(0);
    }
    expect(v.testLoss).toBe(v.folds[0].testLoss); // fold 1 is shown first
  });

  test('the average is the mean of the fold losses', () => {
    const mean = v.folds.reduce((sum, fold) => sum + fold.testLoss, 0) / v.folds.length;
    expect(v.averageTestLoss).toBeCloseTo(mean, 12);
  });

  test('picking another fold changes the test points but not the average', () => {
    const third = view(after(kfold, { type: 'setFold', fold: 2 }));
    expect(third.test).not.toEqual(v.test);
    expect(third.testLoss).toBe(v.folds[2].testLoss);
    expect(third.averageTestLoss).toBe(v.averageTestLoss);
  });

  test('the average changes much less between shuffles than a single split does', () => {
    const spread = (values: number[]) => Math.max(...values) - Math.min(...values);
    const seeds = [0, 1, 2, 3, 4, 5, 6, 7];
    const single = seeds.map((s) => view({ ...INITIAL, seed: s }).testLoss!);
    const averaged = seeds.map((s) => view({ ...INITIAL, mode: 'kfold', seed: s }).averageTestLoss!);
    expect(spread(averaged)).toBeLessThan(spread(single) / 2);
  });

  test('k stays between 2 and 10, and the chosen fold stays inside it', () => {
    expect(after(kfold, { type: 'setK', k: 1 }).k).toBe(2);
    expect(after(kfold, { type: 'setK', k: 50 }).k).toBe(10);
    const state = after(kfold, { type: 'setK', k: 10 }, { type: 'setFold', fold: 9 }, { type: 'setK', k: 3 });
    expect(state.fold).toBe(2);
    expect(after(kfold, { type: 'setFold', fold: 99 }).fold).toBe(4);
    expect(after(kfold, { type: 'setFold', fold: -3 }).fold).toBe(0);
  });

  test('with 10 folds each fold has 3 points', () => {
    const ten = view(after(kfold, { type: 'setK', k: 10 }));
    expect(ten.folds.every((fold) => fold.size === 3)).toBe(true);
  });
});

describe('general', () => {
  test('the data is the study-hours data', () => {
    const v = view(INITIAL);
    expect([...v.train, ...v.test]).toHaveLength(HOURS_SCORE.length);
  });

  test('reset brings back the first state', () => {
    expect(reduce(after(kfold, { type: 'shuffle' }, { type: 'setK', k: 8 }), { type: 'reset' })).toEqual(INITIAL);
  });
});
