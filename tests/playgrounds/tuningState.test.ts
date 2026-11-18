import { describe, expect, test } from 'vitest';
import {
  DEGREE_RANGE,
  INITIAL,
  LOG_RIDGE_RANGE,
  TEST,
  TRAIN,
  VALIDATION,
  lossMap,
  reduce,
  validationLoss,
  view,
  type Action,
  type State,
} from '../../src/playgrounds/tuningState';

function after(...actions: Action[]): State {
  return actions.reduce(reduce, INITIAL);
}

describe('the data', () => {
  test('is split into 20 training, 10 validation and 10 test points with no overlap', () => {
    expect(TRAIN).toHaveLength(20);
    expect(VALIDATION).toHaveLength(10);
    expect(TEST).toHaveLength(10);
    expect(new Set([...TRAIN, ...VALIDATION, ...TEST].map((p) => `${p.x},${p.y}`)).size).toBe(40);
  });
});

describe('the map of validation loss', () => {
  const map = lossMap();

  test('has one column per degree and covers the whole range of ridge strengths', () => {
    expect(map.values[0]).toHaveLength(DEGREE_RANGE[1] - DEGREE_RANGE[0] + 1);
    expect(map.values.length).toBeGreaterThanOrEqual(15);
    expect(map.values.flat().every((v) => Number.isFinite(v) && v > 0)).toBe(true);
  });

  test('its cells are the validation loss of a model with that degree and ridge strength', () => {
    expect(map.values[0][0]).toBeCloseTo(validationLoss(DEGREE_RANGE[0], LOG_RIDGE_RANGE[0]), 9);
    const lastRow = map.values.length - 1;
    const lastColumn = map.values[0].length - 1;
    expect(map.values[lastRow][lastColumn]).toBeCloseTo(validationLoss(DEGREE_RANGE[1], LOG_RIDGE_RANGE[1]), 9);
  });

  test('a flexible model with almost no ridge is worse than the same model with some ridge', () => {
    expect(validationLoss(12, -4)).toBeGreaterThan(validationLoss(12, 0));
  });

  test('a very strong ridge flattens the curve and makes it bad again', () => {
    expect(validationLoss(5, 3)).toBeGreaterThan(validationLoss(5, -1));
  });
});

describe('grid search', () => {
  test('tries every combination of the chosen values: 3 by 3 gives 9 tries', () => {
    const v = view(INITIAL);
    expect(INITIAL.perAxis).toBe(3);
    expect(v.grid.tries).toHaveLength(9);
    expect(new Set(v.grid.tries.map((t) => t.degree)).size).toBe(3);
    expect(new Set(v.grid.tries.map((t) => t.logRidge)).size).toBe(3);
  });

  test('the tries cover the corners of the search area', () => {
    const tries = view(INITIAL).grid.tries;
    expect(Math.min(...tries.map((t) => t.degree))).toBe(DEGREE_RANGE[0]);
    expect(Math.max(...tries.map((t) => t.degree))).toBe(DEGREE_RANGE[1]);
    expect(Math.min(...tries.map((t) => t.logRidge))).toBe(LOG_RIDGE_RANGE[0]);
    expect(Math.max(...tries.map((t) => t.logRidge))).toBe(LOG_RIDGE_RANGE[1]);
  });

  test('the best try is the one with the smallest validation loss', () => {
    const { tries, best } = view(INITIAL).grid;
    expect(best.loss).toBe(Math.min(...tries.map((t) => t.loss)));
    expect(tries).toContainEqual(best);
  });
});

describe('random search', () => {
  test('uses the same number of tries as the grid', () => {
    for (const perAxis of [2, 4, 6]) {
      const v = view(after({ type: 'setPerAxis', perAxis }));
      expect(v.random.tries).toHaveLength(perAxis * perAxis);
      expect(v.grid.tries).toHaveLength(perAxis * perAxis);
    }
  });

  test('every try is inside the search area, with a whole-number degree', () => {
    for (const t of view(after({ type: 'setPerAxis', perAxis: 6 })).random.tries) {
      expect(Number.isInteger(t.degree)).toBe(true);
      expect(t.degree).toBeGreaterThanOrEqual(DEGREE_RANGE[0]);
      expect(t.degree).toBeLessThanOrEqual(DEGREE_RANGE[1]);
      expect(t.logRidge).toBeGreaterThanOrEqual(LOG_RIDGE_RANGE[0]);
      expect(t.logRidge).toBeLessThanOrEqual(LOG_RIDGE_RANGE[1]);
      expect(t.loss).toBeCloseTo(validationLoss(t.degree, t.logRidge), 9);
    }
  });

  test('tries many more different values of each setting than the grid does', () => {
    const v = view(after({ type: 'setPerAxis', perAxis: 4 }));
    const different = (values: number[]) => new Set(values).size;
    expect(different(v.random.tries.map((t) => t.logRidge))).toBe(16);
    expect(different(v.grid.tries.map((t) => t.logRidge))).toBe(4);
  });

  test('"new random tries" changes the random tries but not the grid', () => {
    const before = view(INITIAL);
    const again = view(after({ type: 'newRandom' }));
    expect(again.random.tries).not.toEqual(before.random.tries);
    expect(again.grid.tries).toEqual(before.grid.tries);
  });
});

describe('results', () => {
  test('each search reports the test loss of the model it chose, as a finite number', () => {
    const v = view(INITIAL);
    for (const search of [v.grid, v.random]) {
      expect(Number.isFinite(search.testLoss)).toBe(true);
      expect(search.testLoss).toBeGreaterThan(0);
    }
  });

  test('a bigger budget finds a validation loss close to the best on the map', () => {
    const map = lossMap();
    const lowest = Math.min(...map.values.flat());
    const v = view(after({ type: 'setPerAxis', perAxis: 6 }));
    expect(v.grid.best.loss).toBeLessThan(1.5 * lowest);
  });

  test('the number of values per setting stays between 2 and 6', () => {
    expect(after({ type: 'setPerAxis', perAxis: 0 }).perAxis).toBe(2);
    expect(after({ type: 'setPerAxis', perAxis: 99 }).perAxis).toBe(6);
  });

  test('reset brings back the first state', () => {
    expect(reduce(after({ type: 'newRandom' }, { type: 'setPerAxis', perAxis: 5 }), { type: 'reset' })).toEqual(INITIAL);
  });
});
