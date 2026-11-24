import { describe, expect, test } from 'vitest';
import fixture from '../fixtures/linear-regression.json';
import { HOURS_SCORE } from '../../src/ml/datasets';
import { fitExact, mse } from '../../src/ml/linearRegression';
import { standardize, standardizeInputs, standardizeX } from '../../src/ml/scaling';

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

describe('scaling only the input', () => {
  test('scaled x has mean 0 and spread 1, and y is left alone', () => {
    const scaler = standardizeX(HOURS_SCORE)!;
    const { mean, sd } = meanAndSd(scaler.points.map((p) => p.x));
    expect(mean).toBeCloseTo(0, 9);
    expect(sd).toBeCloseTo(1, 9);
    expect(scaler.points.map((p) => p.y)).toEqual(HOURS_SCORE.map((p) => p.y));
  });

  test('a line found on the scaled input converts back to the line for the real data', () => {
    const scaler = standardizeX(HOURS_SCORE)!;
    const back = scaler.toOriginal(fitExact(scaler.points)!);
    expect(back.w).toBeCloseTo(fixture.exact.w, 9);
    expect(back.b).toBeCloseTo(fixture.exact.b, 9);
  });

  test('the starting line (slope 0, intercept 0) is the same line before and after scaling', () => {
    expect(standardizeX(HOURS_SCORE)!.toOriginal({ w: 0, b: 0 })).toEqual({ w: 0, b: 0 });
  });

  test('the loss of a line is the same number in scaled and real units', () => {
    const scaler = standardizeX(HOURS_SCORE)!;
    const scaledLine = { w: 5, b: 30 };
    expect(mse(scaler.points, scaledLine)).toBeCloseTo(mse(HOURS_SCORE, scaler.toOriginal(scaledLine)), 9);
  });

  test('data with no spread in x, or no data, cannot be scaled', () => {
    expect(standardizeX([{ x: 2, y: 1 }, { x: 2, y: 5 }])).toBeNull();
    expect(standardizeX([])).toBeNull();
  });

  test('data with no spread in y can still be scaled', () => {
    expect(standardizeX([{ x: 1, y: 4 }, { x: 2, y: 4 }])).not.toBeNull();
  });
});

describe('standardizeInputs: the two inputs of a classifier brought to mean 0 and spread 1', () => {
  test('every input loses its centre and is divided by its spread, and both numbers are returned for the way back', () => {
    const scaled = standardizeInputs([{ x: 1, y: 2 }, { x: 3, y: 6 }]);
    expect(scaled.centre).toEqual([2, 4]);
    expect(scaled.spread).toEqual([1, 2]);
    expect(scaled.rows).toEqual([[-1, -1], [1, 1]]);
  });

  test('an input that never changes has spread 0 and becomes 0 in every row', () => {
    const scaled = standardizeInputs([{ x: 2, y: 1 }, { x: 2, y: 5 }, { x: 2, y: 3 }]);
    expect(scaled.spread[0]).toBe(0);
    expect(scaled.centre).toEqual([2, 3]);
    expect(scaled.rows.map((row) => row[0])).toEqual([0, 0, 0]);
    const spreadY = Math.sqrt(8 / 3);
    expect(scaled.rows.map((row) => row[1])).toEqual([-2 / spreadY, 2 / spreadY, 0]);
  });
});
