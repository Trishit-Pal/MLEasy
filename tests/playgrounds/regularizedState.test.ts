import { describe, expect, test } from 'vitest';
import { DEGREE, INITIAL, LOG_ALPHA_RANGE, TEST, TRAIN, X_DOMAIN, Y_DOMAIN, reduce, view, type Action, type State } from '../../src/playgrounds/regularizedState';

function after(...actions: Action[]): State {
  return actions.reduce(reduce, INITIAL);
}

describe('the curve with a penalty', () => {
  test('starts with ridge at strength 0.01 on 15 training points, with 25 test points kept aside', () => {
    const v = view(INITIAL);
    expect(INITIAL).toMatchObject({ penalty: 'ridge', logAlpha: -2 });
    expect(TRAIN).toHaveLength(15);
    expect(TEST).toHaveLength(25);
    expect(v.alpha).toBe(0.01);
    expect(v.weights).toHaveLength(DEGREE);
    expect(v.plainWeights).toHaveLength(DEGREE);
    expect(v.message).toBeNull();
  });

  test('the penalty makes the training loss a little worse and the test loss much better', () => {
    const v = view(INITIAL);
    expect(v.trainLoss).toBeGreaterThan(v.plainTrainLoss);
    expect(v.testLoss).toBeLessThan(v.plainTestLoss / 2);
  });

  test('without a penalty the curve is the plain degree 9 fit', () => {
    const v = view(after({ type: 'setPenalty', penalty: 'none' }));
    expect(v.weights).toEqual(v.plainWeights);
    expect(v.trainLoss).toBe(v.plainTrainLoss);
    expect(v.zeroCount).toBe(0);
  });

  test('ridge only shrinks the weights; lasso sets some of them to exactly 0', () => {
    expect(view(INITIAL).zeroCount).toBe(0);
    const lasso = view(after({ type: 'setPenalty', penalty: 'lasso' }, { type: 'setLogAlpha', logAlpha: 0 }));
    expect(lasso.zeroCount).toBe(7);
    expect(lasso.bars).toHaveLength(DEGREE);
    expect(lasso.bars.filter((bar) => bar.height === 0)).toHaveLength(7);
  });

  test('a stronger penalty gives smaller weights', () => {
    const size = (logAlpha: number) => Math.hypot(...view(after({ type: 'setLogAlpha', logAlpha })).weights);
    expect(size(-2)).toBeGreaterThan(size(0));
    expect(size(0)).toBeGreaterThan(size(2));
  });

  test('the strongest lasso leaves no weight at all, and the page says that the model is now a flat line', () => {
    const v = view(after({ type: 'setPenalty', penalty: 'lasso' }, { type: 'setLogAlpha', logAlpha: LOG_ALPHA_RANGE[1] }));
    expect(v.zeroCount).toBe(DEGREE);
    expect(v.message?.text).toContain('flat line');
    expect(new Set(v.curve.map((p) => p.y)).size).toBe(1);
  });

  test('the bars show the nine weights, on an axis that always holds 0 and every bar', () => {
    for (const logAlpha of [-4, 0, 3]) {
      const v = view(after({ type: 'setLogAlpha', logAlpha }));
      expect(v.bars.map((bar) => bar.height)).toEqual(v.weights);
      expect(v.bars.map((bar) => bar.x)).toEqual([1, 2, 3, 4, 5, 6, 7, 8, 9]);
      const [low, high] = v.barDomain;
      expect(low).toBeLessThan(0);
      expect(high).toBeGreaterThan(0);
      for (const bar of v.bars) expect(bar.height > low && bar.height < high).toBe(true);
    }
  });

  test('the size of all the weights together is reported, next to the size without a penalty', () => {
    const v = view(INITIAL);
    expect(v.weightSize).toBeCloseTo(Math.hypot(...v.weights), 12);
    expect(v.plainWeightSize).toBeGreaterThan(10 * v.weightSize);
  });

  test('the settings stay inside their ranges', () => {
    expect(after({ type: 'setLogAlpha', logAlpha: 99 }).logAlpha).toBe(LOG_ALPHA_RANGE[1]);
    expect(after({ type: 'setLogAlpha', logAlpha: -99 }).logAlpha).toBe(LOG_ALPHA_RANGE[0]);
    expect(after({ type: 'setLogAlpha', logAlpha: NaN }).logAlpha).toBe(INITIAL.logAlpha);
    expect(after({ type: 'setMix', mix: 5 }).mix).toBe(0.9);
    expect(after({ type: 'setMix', mix: -5 }).mix).toBe(0.1);
  });

  test('at both ends of the strength slider, for every penalty, nothing handed to the graphs is wild or not a number', () => {
    for (const penalty of ['none', 'ridge', 'lasso', 'elastic'] as const) {
      for (const logAlpha of LOG_ALPHA_RANGE) {
        const v = view(after({ type: 'setPenalty', penalty }, { type: 'setLogAlpha', logAlpha }));
        const span = Y_DOMAIN[1] - Y_DOMAIN[0];
        const numbers = [...v.weights, v.trainLoss, v.testLoss, ...v.curve.map((p) => p.y), ...v.plainCurve.map((p) => p.y)];
        expect(numbers.every(Number.isFinite), `${penalty} ${logAlpha}`).toBe(true);
        expect(v.curve.every((p) => p.y >= Y_DOMAIN[0] - span && p.y <= Y_DOMAIN[1] + span)).toBe(true);
      }
    }
  });

  test('a dragged training point stays on the graph and changes the fit; the test points cannot be moved', () => {
    const state = after({ type: 'movePoint', index: 0, p: { x: 99, y: -99 } });
    const v = view(state);
    expect(v.train[0]).toEqual({ x: X_DOMAIN[1], y: Y_DOMAIN[0] });
    expect(v.weights).not.toEqual(view(INITIAL).weights);
    expect(after({ type: 'movePoint', index: TRAIN.length, p: { x: 1, y: 1 } })).toBe(INITIAL);
    expect(reduce(state, { type: 'reset' })).toEqual(INITIAL);
  });

  test('when every training point sits at the same x there is nothing to fit, and the page says so', () => {
    let state = INITIAL;
    for (let index = 0; index < TRAIN.length; index++) state = reduce(state, { type: 'movePoint', index, p: { x: 2, y: 10 + index } });
    const v = view(state);
    expect(v.message?.text).toContain('same x');
    expect(v.weights.every((w) => w === 0)).toBe(true);
    expect([v.trainLoss, v.testLoss, ...v.curve.map((p) => p.y)].every(Number.isFinite)).toBe(true);
  });
});
