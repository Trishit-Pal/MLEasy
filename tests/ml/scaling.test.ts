import { describe, expect, test } from 'vitest';
import fixture from '../fixtures/linear-regression.json';
import { HOURS_SCORE } from '../../src/ml/datasets';
import { fitExact } from '../../src/ml/linearRegression';
import { standardize } from '../../src/ml/scaling';

function meanAndSd(values: number[]): { mean: number; sd: number } {
  const mean = values.reduce((sum, v) => sum + v, 0) / values.length;
  const sd = Math.sqrt(values.reduce((sum, v) => sum + (v - mean) ** 2, 0) / values.length);
  return { mean, sd };
}

describe('scaling the data', () => {
  test('scaled x and y have mean 0 and spread 1', () => {
    const scaler = standardize(HOURS_SCORE)!;
    for (const values of [scaler.points.map((p) => p.x), scaler.points.map((p) => p.y)]) {
      const { mean, sd } = meanAndSd(values);
      expect(mean).toBeCloseTo(0, 9);
      expect(sd).toBeCloseTo(1, 9);
    }
  });

  test('the fit on scaled data matches scikit-learn on scaled data', () => {
    const line = fitExact(standardize(HOURS_SCORE)!.points)!;
    expect(line.w).toBeCloseTo(fixture.standardized.w, 9);
    expect(line.b).toBeCloseTo(fixture.standardized.b, 9);
  });

  test('a line found on scaled data converts back to the line for the real data', () => {
    const scaler = standardize(HOURS_SCORE)!;
    const back = scaler.toOriginal(fitExact(scaler.points)!);
    expect(back.w).toBeCloseTo(fixture.exact.w, 9);
    expect(back.b).toBeCloseTo(fixture.exact.b, 9);
  });

  test('data with no spread in y cannot be scaled', () => {
    expect(standardize([{ x: 1, y: 4 }, { x: 2, y: 4 }, { x: 3, y: 4 }])).toBeNull();
  });

  test('data with no spread in x cannot be scaled', () => {
    expect(standardize([{ x: 2, y: 1 }, { x: 2, y: 5 }])).toBeNull();
  });

  test('no points cannot be scaled', () => {
    expect(standardize([])).toBeNull();
  });
});
