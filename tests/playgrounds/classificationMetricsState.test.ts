import { describe, expect, test } from 'vitest';
import fixture from '../fixtures/core.json';
import { EXAMPLES, view } from '../../src/playgrounds/classificationMetricsState';

describe('classification metrics at a threshold', () => {
  test('there are 20 examples of each class', () => {
    expect(EXAMPLES.filter((e) => e.label === 1)).toHaveLength(20);
    expect(EXAMPLES.filter((e) => e.label === 0)).toHaveLength(20);
  });

  test.each(['0.3', '0.5', '0.7'] as const)('threshold %s matches scikit-learn', (key) => {
    const expected = fixture.classification[key];
    const v = view(Number(key));
    expect(v.table).toEqual({ tp: expected.tp, fp: expected.fp, tn: expected.tn, fn: expected.fn });
    expect(v.accuracy).toBeCloseTo(expected.accuracy, 12);
    expect(v.precision).toBeCloseTo(expected.precision, 12);
    expect(v.recall).toBeCloseTo(expected.recall, 12);
    expect(v.f1).toBeCloseTo(expected.f1, 12);
    expect(v.notes).toEqual([]);
  });

  test('a threshold above every score calls nothing "yes": precision has no value and the page says why (Review Focus 5)', () => {
    const v = view(1);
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
    const v = view(0);
    expect(v.table).toEqual({ tp: 20, fp: 20, tn: 0, fn: 0 });
    expect(v.recall).toBe(1);
    expect(v.precision).toBe(0.5);
    expect(v.current).toEqual({ x: 1, y: 1 });
  });

  test('the ROC curve runs from (0, 0) to (1, 1) and its area matches scikit-learn', () => {
    const v = view(0.5);
    expect(v.roc[0]).toEqual({ x: 0, y: 0 });
    expect(v.roc[v.roc.length - 1]).toEqual({ x: 1, y: 1 });
    expect(v.auc).toBeCloseTo(fixture.auc, 12);
  });

  test('the marked point is the false-positive rate and the recall at the threshold', () => {
    const v = view(0.5);
    expect(v.current.x).toBeCloseTo(2 / 20, 12);
    expect(v.current.y).toBeCloseTo(15 / 20, 12);
  });

  test('the ROC curve does not depend on the threshold', () => {
    expect(view(0.2).roc).toEqual(view(0.9).roc);
  });
});
