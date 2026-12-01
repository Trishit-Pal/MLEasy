import { describe, expect, test } from 'vitest';
import fixture from '../fixtures/statistics.json';
import {
  cdfOf,
  conditionalMean,
  conditionalOnX,
  correlationOf,
  covarianceOf,
  drawFrom,
  expectedValue,
  independentTable,
  isIndependent,
  marginals,
  varianceOf,
  type Pmf,
} from '../../src/ml/randomVariable';

// NumPy and scipy.stats.rv_discrete agree with each other on every value of the fixture (scripts/fixtures/statistics.py).
const DIGITS = 12; // within 1e-12

const close = (actual: number | null, expected: number | null) => {
  if (expected === null) return expect(actual).toBeNull();
  expect(actual).not.toBeNull();
  expect(actual!).toBeCloseTo(expected, DIGITS);
};
const closeList = (actual: number[] | null, expected: number[] | null) => {
  if (expected === null) return expect(actual).toBeNull();
  expect(actual).toHaveLength(expected.length);
  expected.forEach((value, i) => close(actual![i], value));
};
const pmfOf = (ref: { values: number[]; chances: number[] }): Pmf => ref.values.map((value, i) => ({ value, chance: ref.chances[i] }));

const { dice, joints } = fixture.randomVariables;

describe.each([
  ['the fair die', dice.fair],
  ['the half-loaded die', dice.halfLoaded],
  ['the trick die (a second 6 instead of the 1)', dice.trick],
  ['the sum of two fair dice', dice.twoDice],
] as const)('%s agrees with NumPy and scipy.stats.rv_discrete', (_, ref) => {
  const pmf = pmfOf(ref);

  test('E[X] and Var(X)', () => {
    close(expectedValue(pmf), ref.mean);
    close(varianceOf(pmf), ref.variance);
  });

  test('the CDF, as np.cumsum of the chances', () => {
    const cdf = cdfOf(pmf)!;
    expect(cdf.map((step) => step.value)).toEqual(ref.values);
    closeList(cdf.map((step) => step.chance), ref.cdf);
  });
});

describe.each([
  ['the 20 families', joints.families],
  ['the table with covariance 0 that is not independent', joints.zeroCovariance],
  ['a table with an empty row', joints.emptyRow],
  ['a table of zeros', joints.allZero],
] as const)('%s: a joint table agrees with NumPy', (_, ref) => {
  const joint = ref.counts.map((row) => [...row]);
  const xs = [...ref.xValues];
  const ys = [...ref.yValues];

  test('the margins and the independent table with the same margins', () => {
    const m = marginals(joint);
    if (ref.marginals === null) expect(m).toBeNull();
    else {
      closeList(m!.x, ref.marginals.x);
      closeList(m!.y, ref.marginals.y);
    }
    const table = independentTable(joint);
    if (ref.independentTable === null) expect(table).toBeNull();
    else ref.independentTable.forEach((row, i) => closeList(table![i], row));
  });

  test('the chances and the mean of Y in each row (given X), null for an empty row', () => {
    ref.conditional.forEach((row, i) => closeList(conditionalOnX(joint, i), row));
    ref.conditionalMean.forEach((mean, i) => close(conditionalMean(joint, i, ys), mean));
  });

  test('independence, covariance and correlation', () => {
    expect(isIndependent(joint)).toBe(ref.independent);
    close(covarianceOf(joint, xs, ys), ref.covariance);
    close(correlationOf(joint, xs, ys), ref.correlation);
  });
});

describe('values at the edge', () => {
  const fair: Pmf = [1, 2, 3, 4, 5, 6].map((value) => ({ value, chance: 1 / 6 }));

  test('a PMF that is empty, has a negative chance, or does not add up to 1 has no E[X], no Var(X) and no CDF', () => {
    const bad: Pmf[] = [
      [],
      [{ value: 1, chance: 1.2 }, { value: 2, chance: -0.2 }],
      [{ value: 1, chance: 0.5 }, { value: 2, chance: 0.4 }],
      [{ value: 1, chance: 0.5 }, { value: 2, chance: 0.6 }],
    ];
    for (const pmf of bad) {
      expect(expectedValue(pmf)).toBeNull();
      expect(varianceOf(pmf)).toBeNull();
      expect(cdfOf(pmf)).toBeNull();
      expect(drawFrom(pmf, 10, 1)).toBeNull();
    }
  });

  test('a value or a chance that is not a number, or values too large to square, give null and never NaN or Infinity', () => {
    const notNumber: Pmf = [{ value: Number.NaN, chance: 0.5 }, { value: 2, chance: 0.5 }];
    const notChance: Pmf = [{ value: 1, chance: Number.NaN }, { value: 2, chance: 1 }];
    const huge: Pmf = [{ value: -1e200, chance: 0.5 }, { value: 1e200, chance: 0.5 }];
    for (const pmf of [notNumber, notChance]) {
      expect(expectedValue(pmf)).toBeNull();
      expect(varianceOf(pmf)).toBeNull();
      expect(cdfOf(pmf)).toBeNull();
    }
    expect(expectedValue(huge)).toBe(0);
    expect(varianceOf(huge)).toBeNull(); // (1e200)² is too large for the computer
    expect(expectedValue([{ value: 1e308, chance: 0.5 }, { value: 1e308, chance: 0.5 }])).toBe(1e308);
  });

  test('the chances of a PMF may add up to 1 with a rounding error (six times 1/6 is 0.9999999999999999)', () => {
    expect(fair.reduce((sum, p) => sum + p.chance, 0)).not.toBe(1);
    expect(expectedValue(fair)).toBeCloseTo(3.5, 12);
  });

  test('the CDF is sorted by value, never goes above 1 and ends at exactly 1', () => {
    const shuffled: Pmf = [{ value: 3, chance: 0.3 }, { value: 1, chance: 0.6 }, { value: 2, chance: 0.1 }];
    const cdf = cdfOf(shuffled)!;
    expect(cdf.map((step) => step.value)).toEqual([1, 2, 3]);
    expect(cdf[1].chance).toBeCloseTo(0.7, 12);
    expect(cdf[2].chance).toBe(1);
    expect(cdfOf(fair)!.every((step) => step.chance <= 1)).toBe(true);
    expect(cdfOf(fair)!.at(-1)!.chance).toBe(1);
  });

  test('a table with no families, a ragged table or a negative count has no margins, no chances and no covariance', () => {
    for (const joint of [[[0, 0, 0], [0, 0, 0]], [[1, 2, 3], [1, 2]], [[1, -2, 3], [1, 2, 3]], [], [[1, Number.NaN, 3], [1, 2, 3]]]) {
      expect(marginals(joint)).toBeNull();
      expect(independentTable(joint)).toBeNull();
      expect(isIndependent(joint)).toBeNull();
      expect(conditionalOnX(joint, 0)).toBeNull();
      expect(covarianceOf(joint, [1, 2], [0, 1, 2])).toBeNull();
      expect(correlationOf(joint, [1, 2], [0, 1, 2])).toBeNull();
    }
  });

  test('a row that does not exist, or values that do not fit the table, give null', () => {
    const joint = [[3, 6, 1], [1, 4, 5]];
    expect(conditionalOnX(joint, 2)).toBeNull();
    expect(conditionalOnX(joint, -1)).toBeNull();
    expect(conditionalMean(joint, 0, [0, 1])).toBeNull();
    expect(covarianceOf(joint, [1, 2, 3], [0, 1, 2])).toBeNull();
    expect(covarianceOf(joint, [1, Number.NaN], [0, 1, 2])).toBeNull();
    expect(correlationOf(joint, [1, 2], [0, 1])).toBeNull();
  });

  test('when every family has the same number of cars, X has no spread: the covariance is 0 and the correlation is not defined', () => {
    const oneRow = [[3, 6, 1], [0, 0, 0]];
    expect(covarianceOf(oneRow, [1, 2], [0, 1, 2])).toBe(0);
    expect(correlationOf(oneRow, [1, 2], [0, 1, 2])).toBeNull();
    expect(isIndependent(oneRow)).toBe(true);
  });

  test('the correlation stays between -1 and 1, even where rounding would give a little more', () => {
    // all cases on a rising straight line; without the clamp: 1.0000000000000002
    expect(correlationOf([[1, 0], [0, 2]], [1, 3], [2, 5])).toBe(1);
  });

  test('the independent table keeps the margins, and it is independent', () => {
    const joint = [[3, 6, 1], [1, 4, 6]];
    const table = independentTable(joint)!;
    closeList(marginals(table)!.x, marginals(joint)!.x);
    closeList(marginals(table)!.y, marginals(joint)!.y);
    expect(isIndependent(table)).toBe(true);
    expect(isIndependent(joint)).toBe(false);
  });

  test('a tolerance below the rounding errors of the independent table calls it not independent', () => {
    const table = independentTable([[3, 6, 1], [1, 4, 6]])!;
    expect(isIndependent(table, 0)).toBe(false);
    expect(isIndependent(table)).toBe(true);
  });

  test('no input is changed', () => {
    const joint = [[3, 6, 1], [1, 4, 5]];
    const pmf: Pmf = [{ value: 2, chance: 0.5 }, { value: 1, chance: 0.5 }];
    Object.freeze(pmf);
    joint.forEach((row) => Object.freeze(row));
    Object.freeze(joint);
    expect(() => [marginals(joint), independentTable(joint), conditionalOnX(joint, 1), cdfOf(pmf), drawFrom(pmf, 5, 1)]).not.toThrow();
    expect(pmf.map((p) => p.value)).toEqual([2, 1]);
  });
});

describe('throwing many times', () => {
  const fair: Pmf = [1, 2, 3, 4, 5, 6].map((value) => ({ value, chance: 1 / 6 }));

  test('the same seed gives the same throws; every throw is a value of the PMF', () => {
    const throws = drawFrom(fair, 1000, 7)!;
    expect(throws).toEqual(drawFrom(fair, 1000, 7));
    expect(throws.every((t) => [1, 2, 3, 4, 5, 6].includes(t))).toBe(true);
    expect(drawFrom(fair, 0, 7)).toEqual([]);
  });

  test('a value with chance 0 never comes up, and the shares come close to the chances', () => {
    const trick: Pmf = dice.trick.values.map((value, i) => ({ value, chance: dice.trick.chances[i] }));
    const throws = drawFrom(trick, 6000, 3)!;
    expect(throws.includes(1)).toBe(false);
    const sixes = throws.filter((t) => t === 6).length / throws.length;
    expect(sixes).toBeGreaterThan(0.3);
    expect(sixes).toBeLessThan(0.37);
  });

  test('the average of 1,000 throws of a fair die is about 3.5', () => {
    const throws = drawFrom(fair, 1000, 1)!;
    const average = throws.reduce((sum, t) => sum + t, 0) / throws.length;
    expect(Math.abs(average - 3.5)).toBeLessThan(0.2);
  });

  test('a count that is not a whole number of 0 or more gives null', () => {
    expect(drawFrom(fair, -1, 1)).toBeNull();
    expect(drawFrom(fair, 2.5, 1)).toBeNull();
    expect(drawFrom(fair, Number.NaN, 1)).toBeNull();
  });
});
