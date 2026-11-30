import { describe, expect, test } from 'vitest';
import fixture from '../fixtures/statistics.json';
import { correlation, covariance, fences, median, modes, outliers, quantile, quartiles, skewness, spread, variance } from '../../src/ml/describe';

// NumPy, SciPy and pandas agree with each other on every value of the fixture (scripts/fixtures/statistics.py).
const DIGITS = 9; // within 1e-9

const close = (actual: number | null, expected: number | null) => {
  if (expected === null) return expect(actual).toBeNull();
  expect(actual).not.toBeNull();
  expect(actual!).toBeCloseTo(expected, DIGITS);
};

const lists = [
  ['the 9 travel times', fixture.commute],
  ['the 9 travel times and the far-away point', fixture.withFarAway],
  ['one value', fixture.edgeCases[0]],
  ['three equal values', fixture.edgeCases[1]],
  ['two values', fixture.edgeCases[2]],
] as const;

describe.each(lists)('%s agree with NumPy, SciPy and pandas', (_, ref) => {
  const values = [...ref.values];

  test('median, quartiles, the 90th percentile and the IQR (straight-line interpolation)', () => {
    close(median(values), ref.median);
    close(quantile(values, 0.9), ref.p90);
    const q = quartiles(values)!;
    close(q.q1, ref.q1);
    close(q.q2, ref.q2);
    close(q.q3, ref.q3);
    close(q.iqr, ref.iqr);
  });

  test('the modes, as pandas .mode() lists them', () => {
    expect(modes(values)).toEqual(ref.modes);
  });

  test('both variances and both spreads: divided by n (np.var) and by n - 1 (pandas .var())', () => {
    close(variance(values, 'n'), ref.varianceN);
    close(variance(values, 'n-1'), ref.varianceN1);
    close(spread(values, 'n'), ref.spreadN);
    close(spread(values, 'n-1'), ref.spreadN1);
  });

  test('the skewness, as scipy.stats.skew gives it (dividing by n)', () => {
    close(skewness(values), ref.skewness);
  });

  test('the fences of the 1.5 × IQR rule and the points outside them', () => {
    const f = fences(values)!;
    close(f.low, ref.fences.low);
    close(f.high, ref.fences.high);
    expect(outliers(values)).toEqual(ref.outliers);
  });
});

const pairs = [
  ['the 5 students', fixture.students],
  ['the rising line', fixture.shapes.rising],
  ['the falling line', fixture.shapes.falling],
  ['the cloud', fixture.shapes.cloud],
  ['the curve', fixture.shapes.curve],
  ['equal hours', fixture.edgePairs[0]],
  ['equal scores', fixture.edgePairs[1]],
  ['two points', fixture.edgePairs[2]],
] as const;

describe.each(pairs)('%s: covariance and correlation agree with NumPy, pandas and SciPy', (_, ref) => {
  test('covariance divides by n - 1 (np.cov, pandas .cov()); correlation as np.corrcoef', () => {
    close(covariance([...ref.xs], [...ref.ys]), ref.covariance);
    close(correlation([...ref.xs], [...ref.ys]), ref.correlation);
  });
});

describe('values at the edge (Review Focus 3)', () => {
  test('an empty list has no median, no quartiles, no spread and no skewness, and no modes or outliers', () => {
    expect(median([])).toBeNull();
    expect(quantile([], 0.5)).toBeNull();
    expect(quartiles([])).toBeNull();
    expect(variance([], 'n')).toBeNull();
    expect(spread([], 'n-1')).toBeNull();
    expect(skewness([])).toBeNull();
    expect(fences([])).toBeNull();
    expect(modes([])).toEqual([]);
    expect(outliers([])).toEqual([]);
  });

  test('one value: the spread that divides by n - 1 is not defined (it would divide by 0)', () => {
    expect(variance([5], 'n-1')).toBeNull();
    expect(spread([5], 'n-1')).toBeNull();
    expect(variance([5], 'n')).toBe(0);
    expect(skewness([5])).toBeNull();
  });

  test('values that are all the same: the spread is exactly 0 and the skewness is not defined, also when the mean has a rounding error', () => {
    const same = [0.1, 0.1, 0.1]; // (0.1 + 0.1 + 0.1) / 3 is 0.10000000000000002, not 0.1
    expect(variance(same, 'n')).toBe(0);
    expect(spread(same, 'n-1')).toBe(0);
    expect(skewness(same)).toBeNull();
  });

  test('no outlier is flagged when the IQR is 0, even though the plain rule would flag every other value', () => {
    const mostlyFives = [5, 5, 5, 5, 5, 9];
    expect(quartiles(mostlyFives)!.iqr).toBe(0);
    expect(outliers(mostlyFives)).toEqual([]);
    expect(outliers([4, 4, 4])).toEqual([]);
  });

  test('correlation is not defined when one list has no spread, or with fewer than two points; covariance needs two points', () => {
    expect(correlation([2, 2, 2], [1, 5, 9])).toBeNull();
    expect(correlation([1, 5, 9], [0.1, 0.1, 0.1])).toBeNull();
    expect(correlation([3], [4])).toBeNull();
    expect(covariance([3], [4])).toBeNull();
    expect(covariance([], [])).toBeNull();
  });

  test('two lists of different lengths have no covariance and no correlation', () => {
    expect(covariance([1, 2, 3], [1, 2])).toBeNull();
    expect(correlation([1, 2, 3], [1, 2])).toBeNull();
  });

  test('a share outside 0 to 1, or one that is not a number, has no quantile', () => {
    expect(quantile([1, 2, 3], -0.1)).toBeNull();
    expect(quantile([1, 2, 3], 1.1)).toBeNull();
    expect(quantile([1, 2, 3], Number.NaN)).toBeNull();
    expect(quantile([1, 2, 3], 0)).toBe(1);
    expect(quantile([1, 2, 3], 1)).toBe(3);
  });

  test('correlation stays between -1 and 1 and the order of the values does not matter for the middle numbers', () => {
    expect(correlation([1, 2, 3, 4], [2.2, 4.4, 6.6, 8.8])).toBeLessThanOrEqual(1);
    expect(median([30, 12, 25, 14, 15, 22, 18, 20, 15])).toBe(18);
    expect(modes([3, 1, 3, 1, 2])).toEqual([1, 3]);
  });

  test('the input list is never changed', () => {
    const values = [3, 1, 2];
    quartiles(values);
    median(values);
    expect(values).toEqual([3, 1, 2]);
  });
});
