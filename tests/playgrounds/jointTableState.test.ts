import { describe, expect, test } from 'vitest';
import fixture from '../fixtures/statistics.json';
import {
  INITIAL,
  MAX_COUNT,
  ZERO_COVARIANCE_COUNTS,
  reduce,
  view,
  type Action,
  type State,
} from '../../src/playgrounds/jointTableState';

const after = (...actions: Action[]): State => actions.reduce(reduce, INITIAL);
const DIGITS = 12;

describe('the playground "Two things at once"', () => {
  test('starts with the 20 families and matches the NumPy fixture', () => {
    const ref = fixture.randomVariables.joints.families;
    expect(INITIAL.counts).toEqual(ref.counts);
    const v = view(INITIAL);
    expect(v.total).toBe(20);
    expect(v.independent).toBe(ref.independent);
    expect(v.covariance).toBeCloseTo(ref.covariance!, DIGITS);
    expect(v.correlation).toBeCloseTo(ref.correlation!, DIGITS);
    expect(v.conditionalMeanY).toBeCloseTo(ref.conditionalMean[0]!, DIGITS);
    ref.conditional[0]!.forEach((c, j) => expect(v.conditionalY![j]).toBeCloseTo(c, DIGITS));
    expect(v.message).toBeNull();
  });

  test('selecting the second row updates conditional chances and conditional mean', () => {
    const ref = fixture.randomVariables.joints.families;
    const v = view(after({ type: 'selectRow', row: 1 }));
    expect(v.conditionalMeanY).toBeCloseTo(ref.conditionalMean[1]!, DIGITS);
    ref.conditional[1]!.forEach((c, j) => expect(v.conditionalY![j]).toBeCloseTo(c, DIGITS));
  });

  test('zero-covariance preset has covariance 0 and is still not independent', () => {
    const ref = fixture.randomVariables.joints.zeroCovariance;
    const state = after({ type: 'useZeroCovariance' });
    expect(state.counts).toEqual(ZERO_COVARIANCE_COUNTS);
    const v = view(state);
    expect(v.covariance).toBeCloseTo(ref.covariance!, DIGITS);
    expect(v.correlation).toBeCloseTo(ref.correlation!, DIGITS);
    expect(v.independent).toBe(false);
  });

  test('fill independent table keeps row and column totals and makes X and Y independent', () => {
    const before = view(INITIAL);
    const state = after({ type: 'stepCell', row: 0, col: 0, delta: 1 }, { type: 'makeIndependent' });
    const afterInd = view(state);
    const beforeChanged = view(after({ type: 'stepCell', row: 0, col: 0, delta: 1 }));
    expect(afterInd.total).toBeCloseTo(beforeChanged.total, 9);
    beforeChanged.rowTotals.forEach((rt, i) => expect(afterInd.rowTotals[i]).toBeCloseTo(rt, 9));
    beforeChanged.colTotals.forEach((ct, j) => expect(afterInd.colTotals[j]).toBeCloseTo(ct, 9));
    expect(afterInd.independent).toBe(true);
    expect(afterInd.covariance).toBeCloseTo(0, 9);
    expect(before.independent).toBe(false);
  });

  test('cell step buttons clamp between 0 and 99 and ignore out-of-range cells', () => {
    let s = INITIAL;
    for (let i = 0; i < 10; i++) s = reduce(s, { type: 'stepCell', row: 0, col: 0, delta: -1 });
    expect(s.counts[0][0]).toBe(0);
    for (let i = 0; i < 105; i++) s = reduce(s, { type: 'stepCell', row: 0, col: 0, delta: 1 });
    expect(s.counts[0][0]).toBe(MAX_COUNT);
    expect(reduce(INITIAL, { type: 'stepCell', row: 5, col: 0, delta: 1 })).toEqual(INITIAL);
  });

  test('an empty row gives null conditional chances and conditional mean with a plain message', () => {
    const emptyRow0 = after(
      { type: 'stepCell', row: 0, col: 0, delta: -1 },
      { type: 'stepCell', row: 0, col: 0, delta: -1 },
      { type: 'stepCell', row: 0, col: 0, delta: -1 },
      ...Array.from({ length: 6 }, (): Action => ({ type: 'stepCell', row: 0, col: 1, delta: -1 })),
      { type: 'stepCell', row: 0, col: 2, delta: -1 },
    );
    const v = view(emptyRow0);
    expect(v.rowTotals[0]).toBe(0);
    expect(v.conditionalY).toBeNull();
    expect(v.conditionalMeanY).toBeNull();
    expect(v.correlation).toBeNull();
    expect(v.message?.text).toContain('not defined');
  });

  test('an all-zero table gives null metrics, warning message, and no NaN or Infinity', () => {
    const clearRow = (row: number, counts: number[]): Action[] =>
      counts.flatMap((c, col) => Array.from({ length: c }, (): Action => ({ type: 'stepCell', row, col, delta: -1 })));
    const zeroed = after(...clearRow(0, INITIAL.counts[0]), ...clearRow(1, INITIAL.counts[1]));
    const v = view(zeroed);
    expect(v.total).toBe(0);
    expect(v.marginalX).toBeNull();
    expect(v.marginalY).toBeNull();
    expect(v.conditionalY).toBeNull();
    expect(v.conditionalMeanY).toBeNull();
    expect(v.independent).toBeNull();
    expect(v.covariance).toBeNull();
    expect(v.correlation).toBeNull();
    expect(v.message?.tone).toBe('warning');
    expect(v.message?.text).toContain('not defined');
    // clicking makeIndependent on an all-zero table leaves it unchanged
    expect(reduce(zeroed, { type: 'makeIndependent' })).toEqual(zeroed);
  });

  test('no action mutates INITIAL', () => {
    Object.freeze(INITIAL);
    INITIAL.counts.forEach((row) => Object.freeze(row));
    Object.freeze(INITIAL.counts);
    expect(() => view(after({ type: 'stepCell', row: 0, col: 0, delta: 1 }, { type: 'makeIndependent' }, { type: 'reset' }))).not.toThrow();
  });
});
