import { describe, expect, test } from 'vitest';
import {
  DEGREE,
  INITIAL,
  LOG_ALPHA_RANGE,
  SHAPE_BEST,
  SHAPE_INITIAL,
  TEST,
  TRAIN,
  X_DOMAIN,
  Y_DOMAIN,
  reduce,
  reduceShape,
  shapeView,
  view,
  type Action,
  type ShapeAction,
  type ShapeState,
  type State,
} from '../../src/playgrounds/regularizedState';

function after(...actions: Action[]): State {
  return actions.reduce(reduce, INITIAL);
}
const shapeAfter = (...actions: ShapeAction[]): ShapeState => actions.reduce(reduceShape, SHAPE_INITIAL);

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

describe('the circle and the diamond: why lasso reaches exactly 0', () => {
  test('without a penalty the answer is the lowest point of the loss', () => {
    const v = shapeView(shapeAfter({ type: 'setAlpha', alpha: 0 }));
    expect(v.solution).toEqual(SHAPE_BEST);
  });

  test('ridge pulls both weights towards 0 by the same share, and never to 0', () => {
    const v = shapeView(shapeAfter({ type: 'setPenalty', penalty: 'ridge' }, { type: 'setAlpha', alpha: 1 }));
    expect(v.solution.x).toBeCloseTo(SHAPE_BEST.x / 2, 12);
    expect(v.solution.y).toBeCloseTo(SHAPE_BEST.y / 2, 12);
    const strongest = shapeView(shapeAfter({ type: 'setPenalty', penalty: 'ridge' }, { type: 'setAlpha', alpha: 99 }));
    expect(strongest.zeroCount).toBe(0);
  });

  test('lasso takes the same amount off both weights, so the small one reaches exactly 0 first', () => {
    const half = shapeView(shapeAfter({ type: 'setPenalty', penalty: 'lasso' }, { type: 'setAlpha', alpha: 0.3 }));
    expect(half.solution.x).toBeCloseTo(SHAPE_BEST.x - 0.3, 12);
    expect(half.solution.y).toBeCloseTo(SHAPE_BEST.y - 0.3, 12);
    expect(half.zeroCount).toBe(0);

    const corner = shapeView(shapeAfter({ type: 'setPenalty', penalty: 'lasso' }, { type: 'setAlpha', alpha: 1 }));
    expect(corner.solution).toEqual({ x: SHAPE_BEST.x - 1, y: 0 });
    expect(corner.zeroCount).toBe(1);
  });

  test('the region is a circle for ridge and a diamond for lasso, and the answer lies on its edge', () => {
    const ridge = shapeView(shapeAfter({ type: 'setPenalty', penalty: 'ridge' }, { type: 'setAlpha', alpha: 1 }));
    const radius = Math.hypot(ridge.solution.x, ridge.solution.y);
    for (const p of ridge.region) expect(Math.hypot(p.x, p.y)).toBeCloseTo(radius, 9);

    const lasso = shapeView(shapeAfter({ type: 'setPenalty', penalty: 'lasso' }, { type: 'setAlpha', alpha: 0.3 }));
    const budget = Math.abs(lasso.solution.x) + Math.abs(lasso.solution.y);
    for (const p of lasso.region) expect(Math.abs(p.x) + Math.abs(p.y)).toBeCloseTo(budget, 9);
    expect(lasso.region).toHaveLength(5); // four corners, and back to the first
  });

  test('the loss ring through the answer is a circle around the lowest point', () => {
    const v = shapeView(shapeAfter({ type: 'setPenalty', penalty: 'lasso' }, { type: 'setAlpha', alpha: 1 }));
    const radius = Math.hypot(v.solution.x - SHAPE_BEST.x, v.solution.y - SHAPE_BEST.y);
    for (const p of v.lossRing) expect(Math.hypot(p.x - SHAPE_BEST.x, p.y - SHAPE_BEST.y)).toBeCloseTo(radius, 9);
  });

  test('the strength stays between 0 and its largest value, and a huge lasso strength gives (0, 0)', () => {
    expect(shapeAfter({ type: 'setAlpha', alpha: -3 }).alpha).toBe(0);
    const v = shapeView(shapeAfter({ type: 'setPenalty', penalty: 'lasso' }, { type: 'setAlpha', alpha: 99 }));
    expect(v.solution).toEqual({ x: 0, y: 0 });
    expect(v.zeroCount).toBe(2);
    expect(v.region.every((p) => Number.isFinite(p.x) && Number.isFinite(p.y))).toBe(true);
  });
});
