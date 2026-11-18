import { describe, expect, test } from 'vitest';
import fixture from '../fixtures/core.json';
import wavy from '../../src/data/datasets/wavy.json';
import { polyFit, polyLoss, polyPredict } from '../../src/ml/polynomial';

const train = wavy.slice(0, 20);
const testPoints = wavy.slice(20);

describe('fitting a curve agrees with NumPy', () => {
  test.each([1, 3, 9] as const)('degree %d: predictions, train loss and test loss', (degree) => {
    const model = polyFit(train, degree)!;
    const expected = fixture.poly[String(degree) as '1' | '3' | '9'];
    fixture.ask.forEach((x, i) => expect(polyPredict(model, x)).toBeCloseTo(expected.predict[i], 5));
    expect(polyLoss(model, train)).toBeCloseTo(expected.trainMse, 5);
    expect(polyLoss(model, testPoints)).toBeCloseTo(expected.testMse, 4);
  });
});

describe('ridge (a penalty on big coefficients) agrees with scikit-learn', () => {
  test.each(Object.values(fixture.ridge))('degree $degree, strength $ridge', ({ degree, ridge, predict }) => {
    const model = polyFit(train, degree, ridge)!;
    fixture.ask.forEach((x, i) => expect(polyPredict(model, x)).toBeCloseTo(predict[i], 6));
  });

  test('a stronger penalty gives a flatter curve', () => {
    const spread = (strength: number) => {
      const model = polyFit(train, 9, strength)!;
      const values = Array.from({ length: 50 }, (_, i) => polyPredict(model, (5 * i) / 49));
      return Math.max(...values) - Math.min(...values);
    };
    expect(spread(1000)).toBeLessThan(spread(0.001));
  });
});

describe('edge cases', () => {
  test('a higher degree never has a bigger training loss', () => {
    let previous = Infinity;
    for (let degree = 0; degree <= 12; degree++) {
      const loss = polyLoss(polyFit(train, degree)!, train);
      expect(loss).toBeLessThanOrEqual(previous + 1e-6);
      previous = loss;
    }
  });

  test('the degree is cut down to (number of points - 1) (Review Focus 3)', () => {
    const three = [{ x: 0, y: 1 }, { x: 1, y: 3 }, { x: 2, y: 2 }];
    const model = polyFit(three, 12)!;
    expect(model.degree).toBe(2);
    for (const p of three) expect(polyPredict(model, p.x)).toBeCloseTo(p.y, 8); // passes through all three points
  });

  test('degree 0 is the average', () => {
    const model = polyFit([{ x: 1, y: 2 }, { x: 2, y: 6 }], 0)!;
    expect(polyPredict(model, 99)).toBeCloseTo(4, 12);
  });

  test('one point gives a flat line through it', () => {
    const model = polyFit([{ x: 3, y: 7 }], 5)!;
    expect(model.degree).toBe(0);
    expect(polyPredict(model, 10)).toBeCloseTo(7, 12);
  });

  test('all points above each other give their average, not a crash', () => {
    const model = polyFit([{ x: 2, y: 1 }, { x: 2, y: 5 }], 3)!;
    expect(model.degree).toBe(0);
    expect(polyPredict(model, 2)).toBeCloseTo(3, 12);
  });

  test('no points cannot be fitted', () => {
    expect(polyFit([], 3)).toBeNull();
  });

  test('predictions are finite even far outside the data', () => {
    const model = polyFit(train, 12)!;
    expect(Number.isFinite(polyPredict(model, 50))).toBe(true);
    expect(Number.isFinite(polyPredict(model, -50))).toBe(true);
  });

  test('a degree that is not a whole number or is negative is rounded into range', () => {
    expect(polyFit(train, 2.6)!.degree).toBe(3);
    expect(polyFit(train, -4)!.degree).toBe(0);
  });
});
