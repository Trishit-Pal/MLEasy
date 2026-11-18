import { describe, expect, test } from 'vitest';
import wavy from '../../src/data/datasets/wavy.json';
import { fitRegularized, polynomialTable, softThreshold, type Penalty } from '../../src/ml/regularized';
import fixture from '../fixtures/regularized.json';

const POINTS = wavy.slice(0, 15);
const X = polynomialTable(POINTS.map((p) => p.x), 9);
const Y = POINTS.map((p) => p.y);

const size = (weights: number[]) => Math.hypot(...weights);
// The columns of a degree 9 curve are almost copies of each other, so the step-by-step methods (ours and scikit-learn's)
// creep towards the answer when the penalty is weak. They must agree within half a percent of the largest weight.
const closeEnough = (weights: number[]) => 0.005 * Math.max(1, ...weights.map(Math.abs));
const worstGap = (ours: number[], theirs: number[]) => Math.max(...ours.map((w, i) => Math.abs(w - theirs[i])));

describe('softThreshold: pull a number towards 0, and stop at 0', () => {
  test.each([
    [3, 1, 2],
    [-3, 1, -2],
    [0.4, 1, 0],
    [-0.4, 1, 0],
    [5, 0, 5],
  ])('softThreshold(%f, %f) is %f', (value, amount, expected) => {
    expect(softThreshold(value, amount)).toBe(expected);
  });
});

describe('polynomialTable: one column for each power of the input, squeezed into -1..1', () => {
  test('has one row for each input and one column for each power from 1 to the degree', () => {
    const table = polynomialTable([0, 5, 10], 3);
    expect(table).toEqual([
      [-1, 1, -1],
      [0, 0, 0],
      [1, 1, 1],
    ]);
  });
});

describe('agreement with scikit-learn (features standardised, intercept not penalised)', () => {
  test.each(Object.entries(fixture.ridge))('ridge, alpha %s', (alpha, expected) => {
    const model = fitRegularized(X, Y, 'ridge', Number(alpha));
    expect(worstGap(model.weights, expected.weights)).toBeLessThan(1e-3);
    expect(model.intercept).toBeCloseTo(expected.intercept, 6);
  });

  test.each(Object.entries(fixture.lasso))('lasso, alpha %s', (alpha, expected) => {
    const model = fitRegularized(X, Y, 'lasso', Number(alpha));
    expect(worstGap(model.weights, expected.weights)).toBeLessThan(closeEnough(expected.weights));
    // from a penalty of 0.1 upwards, exactly the same weights are 0 (the fixture rounds nothing: 0 means 0)
    if (Number(alpha) >= 0.1) expect(model.weights.map((w) => w === 0)).toEqual(expected.weights.map((w) => w === 0));
    expect(model.intercept).toBeCloseTo(expected.intercept, 6);
  });

  test.each(Object.entries(fixture.elastic))('elastic net with an even mix, alpha %s', (alpha, expected) => {
    const model = fitRegularized(X, Y, 'elastic', Number(alpha), 0.5);
    expect(worstGap(model.weights, expected.weights)).toBeLessThan(closeEnough(expected.weights));
  });
});

describe('what the penalties do', () => {
  test('no penalty, and a penalty of strength 0, are plain least squares', () => {
    const plain = fitRegularized(X, Y, 'none', 0);
    for (const penalty of ['ridge', 'lasso', 'elastic'] as Penalty[]) {
      expect(worstGap(fitRegularized(X, Y, penalty, 0).weights, plain.weights)).toBeLessThan(1e-6);
    }
    // least squares with 9 free weights fits the 15 points more closely than any penalised model
    expect(plain.trainLoss).toBeLessThan(fitRegularized(X, Y, 'ridge', 1).trainLoss);
  });

  test('a stronger penalty never makes the weights bigger', () => {
    for (const penalty of ['ridge', 'lasso', 'elastic'] as Penalty[]) {
      let before = Infinity;
      for (const alpha of [0.001, 0.01, 0.1, 1, 10, 100]) {
        const now = size(fitRegularized(X, Y, penalty, alpha).weights);
        expect(now, `${penalty} ${alpha}`).toBeLessThanOrEqual(before + 1e-9);
        before = now;
      }
    }
  });

  test('lasso sets weights to exactly 0; ridge only makes them small', () => {
    const lasso = fitRegularized(X, Y, 'lasso', 1);
    const ridge = fitRegularized(X, Y, 'ridge', 100);
    expect(lasso.weights.filter((w) => w === 0)).toHaveLength(7);
    expect(ridge.weights.filter((w) => w === 0)).toHaveLength(0);
  });

  test('a very strong lasso sets every weight to 0: the model is the average of the answers', () => {
    const model = fitRegularized(X, Y, 'lasso', 1000);
    expect(model.weights.every((w) => w === 0)).toBe(true);
    expect(model.intercept).toBeCloseTo(Y.reduce((sum, v) => sum + v, 0) / Y.length, 9);
    expect(model.predict(X[0])).toBeCloseTo(model.intercept, 9);
  });

  test('predict gives the answer for a row of the table', () => {
    const model = fitRegularized(X, Y, 'ridge', 1);
    const loss = X.reduce((sum, row, i) => sum + (model.predict(row) - Y[i]) ** 2, 0) / Y.length;
    expect(loss).toBeCloseTo(model.trainLoss, 9);
  });
});

describe('edge cases never give NaN or Infinity', () => {
  const finite = (model: { weights: number[]; intercept: number; trainLoss: number }) =>
    [...model.weights, model.intercept, model.trainLoss].every(Number.isFinite);

  test('more weights than points, with no penalty and with every penalty at both ends of the range', () => {
    const few = polynomialTable([0, 1, 2, 3], 9);
    const answers = [1, 3, 2, 5];
    for (const penalty of ['none', 'ridge', 'lasso', 'elastic'] as Penalty[]) {
      for (const alpha of [0, 0.0001, 1000]) expect(finite(fitRegularized(few, answers, penalty, alpha)), `${penalty} ${alpha}`).toBe(true);
    }
  });

  test('a column that never changes is ignored (weight 0) instead of dividing by a spread of 0', () => {
    const table = [
      [1, 7],
      [2, 7],
      [3, 7],
    ];
    const model = fitRegularized(table, [2, 4, 6], 'ridge', 0.001);
    expect(model.weights[1]).toBe(0);
    expect(finite(model)).toBe(true);
    expect(model.predict([2, 7])).toBeCloseTo(4, 2);
  });

  test('no rows at all gives a model that predicts 0', () => {
    const model = fitRegularized([], [], 'lasso', 1);
    expect(model.weights).toEqual([]);
    expect(model.predict([])).toBe(0);
  });

  test('a negative or non-finite strength counts as 0', () => {
    const plain = fitRegularized(X, Y, 'none', 0);
    expect(worstGap(fitRegularized(X, Y, 'ridge', -5).weights, plain.weights)).toBeLessThan(1e-6);
    expect(worstGap(fitRegularized(X, Y, 'ridge', NaN).weights, plain.weights)).toBeLessThan(1e-6);
  });
});
