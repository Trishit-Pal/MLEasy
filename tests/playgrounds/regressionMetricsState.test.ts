import { describe, expect, test } from 'vitest';
import { INITIAL, reduce, view, type Action } from '../../src/playgrounds/regressionMetricsState';

function after(...actions: Action[]) {
  return actions.reduce(reduce, INITIAL);
}

describe('regression metrics for a line', () => {
  test('the starting line (slope 5, intercept 20) has the expected errors', () => {
    const v = view(INITIAL);
    expect(v.mae).toBeCloseTo(4.9, 2);
    expect(v.mse).toBeCloseTo(32.1, 2);
    expect(v.rmse).toBeCloseTo(5.67, 2);
    expect(v.r2).toBeCloseTo(0.776, 3);
  });

  test('"use the best line" gives the smallest squared error and the highest R squared', () => {
    const state = after({ type: 'useBest' });
    const v = view(state);
    expect(state.w).toBeCloseTo(7.979, 3);
    expect(state.b).toBeCloseTo(11.166, 3);
    expect(v.mse).toBeCloseTo(14.03, 2);
    expect(v.r2).toBeCloseTo(0.902, 3);
    expect(v.mse!).toBeLessThan(view(INITIAL).mse!);
  });

  test('a flat line at the average score has R squared 0', () => {
    const v = view(after({ type: 'setW', w: 0 }, { type: 'setB', b: 34.3411 }));
    expect(v.r2).toBeCloseTo(0, 3);
  });

  test('a very bad line has a negative R squared', () => {
    expect(view(after({ type: 'setW', w: -5 })).r2!).toBeLessThan(0);
  });

  test('RMSE is the square root of MSE', () => {
    const v = view(INITIAL);
    expect(v.rmse).toBeCloseTo(Math.sqrt(v.mse!), 12);
  });

  test('one point dragged far away raises the squared error much more than the absolute error', () => {
    const before = view(after({ type: 'useBest' }));
    const moved = view(after({ type: 'useBest' }, { type: 'movePoint', index: 0, p: { x: 3.37, y: 110 } }));
    const maeGrowth = moved.mae! / before.mae!;
    const mseGrowth = moved.mse! / before.mse!;
    expect(mseGrowth).toBeGreaterThan(2 * maeGrowth);
  });

  test('reset brings back the first state', () => {
    expect(reduce(after({ type: 'useBest' }, { type: 'movePoint', index: 3, p: { x: 1, y: 1 } }), { type: 'reset' })).toEqual(
      INITIAL,
    );
  });
});
