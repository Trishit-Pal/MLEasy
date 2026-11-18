import { describe, expect, test } from 'vitest';
import fixture from '../fixtures/core.json';
import {
  EXAMPLES,
  REGRESSION_INITIAL,
  classificationView,
  reduceRegression,
  regressionView,
  type RegressionAction,
} from '../../src/playgrounds/metricsState';

function after(...actions: RegressionAction[]) {
  return actions.reduce(reduceRegression, REGRESSION_INITIAL);
}

describe('regression metrics for a line', () => {
  test('the starting line (slope 5, intercept 20) has the expected errors', () => {
    const v = regressionView(REGRESSION_INITIAL);
    expect(v.mae).toBeCloseTo(4.9, 2);
    expect(v.mse).toBeCloseTo(32.1, 2);
    expect(v.rmse).toBeCloseTo(5.67, 2);
    expect(v.r2).toBeCloseTo(0.776, 3);
  });

  test('"use the best line" gives the smallest squared error and the highest R squared', () => {
    const state = after({ type: 'useBest' });
    const v = regressionView(state);
    expect(state.w).toBeCloseTo(7.979, 3);
    expect(state.b).toBeCloseTo(11.166, 3);
    expect(v.mse).toBeCloseTo(14.03, 2);
    expect(v.r2).toBeCloseTo(0.902, 3);
    expect(v.mse!).toBeLessThan(regressionView(REGRESSION_INITIAL).mse!);
  });

  test('a flat line at the average score has R squared 0', () => {
    const v = regressionView(after({ type: 'setW', w: 0 }, { type: 'setB', b: 34.3411 }));
    expect(v.r2).toBeCloseTo(0, 3);
  });

  test('a very bad line has a negative R squared', () => {
    expect(regressionView(after({ type: 'setW', w: -5 })).r2!).toBeLessThan(0);
  });

  test('RMSE is the square root of MSE', () => {
    const v = regressionView(REGRESSION_INITIAL);
    expect(v.rmse).toBeCloseTo(Math.sqrt(v.mse!), 12);
  });

  test('one point dragged far away raises the squared error much more than the absolute error', () => {
    const before = regressionView(after({ type: 'useBest' }));
    const moved = regressionView(after({ type: 'useBest' }, { type: 'movePoint', index: 0, p: { x: 3.37, y: 110 } }));
    const maeGrowth = moved.mae! / before.mae!;
    const mseGrowth = moved.mse! / before.mse!;
    expect(mseGrowth).toBeGreaterThan(2 * maeGrowth);
  });

  test('reset brings back the first state', () => {
    expect(reduceRegression(after({ type: 'useBest' }, { type: 'movePoint', index: 3, p: { x: 1, y: 1 } }), { type: 'reset' })).toEqual(
      REGRESSION_INITIAL,
    );
  });
});

describe('classification metrics at a threshold', () => {
  test('there are 20 examples of each class', () => {
    expect(EXAMPLES.filter((e) => e.label === 1)).toHaveLength(20);
    expect(EXAMPLES.filter((e) => e.label === 0)).toHaveLength(20);
  });

  test.each(['0.3', '0.5', '0.7'] as const)('threshold %s matches scikit-learn', (key) => {
    const expected = fixture.classification[key];
    const v = classificationView(Number(key));
    expect(v.table).toEqual({ tp: expected.tp, fp: expected.fp, tn: expected.tn, fn: expected.fn });
    expect(v.accuracy).toBeCloseTo(expected.accuracy, 12);
    expect(v.precision).toBeCloseTo(expected.precision, 12);
    expect(v.recall).toBeCloseTo(expected.recall, 12);
    expect(v.f1).toBeCloseTo(expected.f1, 12);
    expect(v.notes).toEqual([]);
  });

  test('a threshold above every score calls nothing "yes": precision has no value and the page says why (Review Focus 5)', () => {
    const v = classificationView(1);
    expect(v.table).toEqual({ tp: 0, fp: 0, tn: 20, fn: 20 });
    expect(v.precision).toBeNull();
    expect(v.recall).toBe(0);
    expect(v.f1).toBeNull();
    expect(v.accuracy).toBe(0.5);
    expect(v.notes).toEqual([
      'Nothing is called "yes" at this threshold, so precision cannot be worked out. F1 needs precision, so it has no value either.',
    ]);
    expect(v.current).toEqual({ x: 0, y: 0 });
  });

  test('a threshold of 0 calls everything "yes"', () => {
    const v = classificationView(0);
    expect(v.table).toEqual({ tp: 20, fp: 20, tn: 0, fn: 0 });
    expect(v.recall).toBe(1);
    expect(v.precision).toBe(0.5);
    expect(v.current).toEqual({ x: 1, y: 1 });
  });

  test('the ROC curve runs from (0, 0) to (1, 1) and its area matches scikit-learn', () => {
    const v = classificationView(0.5);
    expect(v.roc[0]).toEqual({ x: 0, y: 0 });
    expect(v.roc[v.roc.length - 1]).toEqual({ x: 1, y: 1 });
    expect(v.auc).toBeCloseTo(fixture.auc, 12);
  });

  test('the marked point is the false-positive rate and the recall at the threshold', () => {
    const v = classificationView(0.5);
    expect(v.current.x).toBeCloseTo(2 / 20, 12);
    expect(v.current.y).toBeCloseTo(15 / 20, 12);
  });

  test('the ROC curve does not depend on the threshold', () => {
    expect(classificationView(0.2).roc).toEqual(classificationView(0.9).roc);
  });
});
