import { describe, expect, test } from 'vitest';
import fixture from '../fixtures/probability.json';
import { histogram, normalCdf, normalPdf, probabilityBetween, sampleNormal, simulate, standardDeviation, average } from '../../src/ml/probability';

describe('the bell curve agrees with SciPy', () => {
  test.each(fixture.points)('height and area to the left at x = $x (mean $mean, spread $sd)', ({ x, mean, sd, pdf, cdf }) => {
    expect(normalPdf(x, mean, sd)).toBeCloseTo(pdf, 10);
    expect(normalCdf(x, mean, sd)).toBeCloseTo(cdf, 6);
  });

  test.each(fixture.between)('chance of a value between $a and $b (mean $mean, spread $sd)', ({ a, b, mean, sd, probability }) => {
    expect(probabilityBetween(a, b, mean, sd)).toBeCloseTo(probability, 6);
  });

  test('the bounds may be given in either order', () => {
    expect(probabilityBetween(1, -1, 0, 1)).toBeCloseTo(probabilityBetween(-1, 1, 0, 1), 12);
  });

  test('the whole curve has an area of 1 and no part has a negative chance', () => {
    expect(probabilityBetween(-50, 50, 0, 1)).toBeCloseTo(1, 6);
    expect(probabilityBetween(2, 2, 0, 1)).toBe(0);
    expect(probabilityBetween(40, 50, 0, 1)).toBeGreaterThanOrEqual(0);
  });
});

describe('simulation', () => {
  test('a coin gives only 0 (tails) and 1 (heads); a die gives 1 to 6', () => {
    expect(new Set(simulate('coin', 500, 1))).toEqual(new Set([0, 1]));
    expect(new Set(simulate('die', 2000, 1))).toEqual(new Set([1, 2, 3, 4, 5, 6]));
  });

  test('the same seed gives the same throws, a different seed different ones', () => {
    expect(simulate('die', 50, 3)).toEqual(simulate('die', 50, 3));
    expect(simulate('die', 50, 3)).not.toEqual(simulate('die', 50, 4));
  });

  test('with many throws the share of heads is close to one half', () => {
    const throws = simulate('coin', 20000, 7);
    expect(Math.abs(average(throws)! - 0.5)).toBeLessThan(0.02);
  });

  test('samples from a bell curve have about the asked mean and spread', () => {
    const values = sampleNormal(20000, 165, 7, 5);
    expect(Math.abs(average(values)! - 165)).toBeLessThan(0.3);
    expect(Math.abs(standardDeviation(values)! - 7)).toBeLessThan(0.3);
  });
});

describe('average and spread', () => {
  test('of 2, 4, 4, 4, 5, 5, 7, 9: average 5 and spread 2', () => {
    const values = [2, 4, 4, 4, 5, 5, 7, 9];
    expect(average(values)).toBe(5);
    expect(standardDeviation(values)).toBe(2);
  });

  test('no values give no average and no spread, not NaN', () => {
    expect(average([])).toBeNull();
    expect(standardDeviation([])).toBeNull();
  });
});

describe('histogram', () => {
  test('counts how many values fall into each bin, as a share per unit of width', () => {
    const bars = histogram([0.1, 0.2, 0.7, 1.4], 0.5, [0, 1.5]);
    expect(bars.map((b) => b.count)).toEqual([2, 1, 1]);
    expect(bars.map((b) => b.x)).toEqual([0.25, 0.75, 1.25]); // middle of each bin
    const totalArea = bars.reduce((sum, b) => sum + b.density * 0.5, 0);
    expect(totalArea).toBeCloseTo(1, 12);
  });

  test('values outside the range are left out, and no values give flat bars', () => {
    expect(histogram([5, -5, 0.3], 0.5, [0, 1]).map((b) => b.count)).toEqual([1, 0]);
    expect(histogram([], 0.5, [0, 1]).every((b) => b.density === 0)).toBe(true);
  });
});
