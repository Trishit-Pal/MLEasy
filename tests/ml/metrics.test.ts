import { describe, expect, test } from 'vitest';
import fixture from '../fixtures/core.json';
import scores from '../../src/data/datasets/scores.json';
import {
  accuracy,
  areaUnderCurve,
  confusion,
  f1,
  mae,
  meanSquaredError,
  precision,
  r2,
  recall,
  rmse,
  rocCurve,
} from '../../src/ml/metrics';

const labels = scores.map((row) => row.label);
const values = scores.map((row) => row.score);

describe('regression metrics agree with scikit-learn', () => {
  const { yTrue, yPred } = fixture.regression;

  test('mean absolute error', () => expect(mae(yTrue, yPred)).toBeCloseTo(fixture.regression.mae, 9));
  test('mean squared error', () => expect(meanSquaredError(yTrue, yPred)).toBeCloseTo(fixture.regression.mse, 9));
  test('root mean squared error', () => expect(rmse(yTrue, yPred)).toBeCloseTo(fixture.regression.rmse, 9));
  test('R squared', () => expect(r2(yTrue, yPred)).toBeCloseTo(fixture.regression.r2, 9));

  test('perfect predictions give zero error and R squared 1', () => {
    expect(mae([1, 2, 3], [1, 2, 3])).toBe(0);
    expect(r2([1, 2, 3], [1, 2, 3])).toBe(1);
  });

  test('always guessing the average gives R squared 0', () => {
    expect(r2([1, 2, 3], [2, 2, 2])).toBeCloseTo(0, 12);
  });

  test('R squared has no value when every real answer is the same', () => {
    expect(r2([4, 4, 4], [3, 4, 5])).toBeNull();
  });

  test('no data gives no value instead of NaN', () => {
    expect(mae([], [])).toBeNull();
    expect(meanSquaredError([], [])).toBeNull();
    expect(rmse([], [])).toBeNull();
    expect(r2([], [])).toBeNull();
  });
});

describe('classification metrics agree with scikit-learn', () => {
  test.each(['0.3', '0.5', '0.7'] as const)('threshold %s', (key) => {
    const expected = fixture.classification[key];
    const table = confusion(labels, values, Number(key));
    expect(table).toEqual({ tp: expected.tp, fp: expected.fp, tn: expected.tn, fn: expected.fn });
    expect(accuracy(table)).toBeCloseTo(expected.accuracy, 12);
    expect(precision(table)).toBeCloseTo(expected.precision, 12);
    expect(recall(table)).toBeCloseTo(expected.recall, 12);
    expect(f1(table)).toBeCloseTo(expected.f1, 12);
  });

  test('a score equal to the threshold counts as "yes"', () => {
    expect(confusion([1], [0.5], 0.5)).toEqual({ tp: 1, fp: 0, tn: 0, fn: 0 });
  });

  test('when nothing is called "yes", precision has no value (Review Focus 5)', () => {
    const table = confusion(labels, values, 2);
    expect(table.tp + table.fp).toBe(0);
    expect(precision(table)).toBeNull();
    expect(recall(table)).toBe(0);
    expect(f1(table)).toBeNull();
  });

  test('when there are no real "yes" examples, recall has no value', () => {
    const table = confusion([0, 0, 0], [0.1, 0.6, 0.9], 0.5);
    expect(recall(table)).toBeNull();
    expect(f1(table)).toBeNull();
    expect(accuracy(table)).toBeCloseTo(1 / 3, 12);
  });

  test('no data gives no accuracy', () => {
    expect(accuracy(confusion([], [], 0.5))).toBeNull();
  });
});

describe('ROC curve', () => {
  const curve = rocCurve(labels, values);

  test('starts at (0, 0) and ends at (1, 1)', () => {
    expect(curve[0]).toMatchObject({ fpr: 0, tpr: 0 });
    expect(curve[curve.length - 1]).toMatchObject({ fpr: 1, tpr: 1 });
  });

  test('never goes left or down', () => {
    for (let i = 1; i < curve.length; i++) {
      expect(curve[i].fpr).toBeGreaterThanOrEqual(curve[i - 1].fpr);
      expect(curve[i].tpr).toBeGreaterThanOrEqual(curve[i - 1].tpr);
    }
  });

  test('the area under it matches scikit-learn', () => {
    expect(areaUnderCurve(curve)).toBeCloseTo(fixture.auc, 12);
  });

  test('scores that separate the classes perfectly give area 1', () => {
    expect(areaUnderCurve(rocCurve([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]))).toBe(1);
  });

  test('tied scores are handled together, giving area 0.5 when every score is equal', () => {
    expect(areaUnderCurve(rocCurve([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]))).toBeCloseTo(0.5, 12);
  });

  test('only one class present gives an empty curve and no area', () => {
    expect(rocCurve([1, 1], [0.2, 0.9])).toEqual([]);
    expect(areaUnderCurve([])).toBeNull();
  });
});
