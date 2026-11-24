import { describe, expect, test } from 'vitest';
import { INITIAL, SHAPE_BEST, reduce, view, type Action, type State } from '../../src/playgrounds/penaltyShapeState';

const shapeAfter = (...actions: Action[]): State => actions.reduce(reduce, INITIAL);

describe('the circle and the diamond: why lasso reaches exactly 0', () => {
  test('without a penalty the answer is the lowest point of the loss', () => {
    const v = view(shapeAfter({ type: 'setAlpha', alpha: 0 }));
    expect(v.solution).toEqual(SHAPE_BEST);
  });

  test('ridge pulls both weights towards 0 by the same share, and never to 0', () => {
    const v = view(shapeAfter({ type: 'setPenalty', penalty: 'ridge' }, { type: 'setAlpha', alpha: 1 }));
    expect(v.solution.x).toBeCloseTo(SHAPE_BEST.x / 2, 12);
    expect(v.solution.y).toBeCloseTo(SHAPE_BEST.y / 2, 12);
    const strongest = view(shapeAfter({ type: 'setPenalty', penalty: 'ridge' }, { type: 'setAlpha', alpha: 99 }));
    expect(strongest.zeroCount).toBe(0);
  });

  test('lasso takes the same amount off both weights, so the small one reaches exactly 0 first', () => {
    const half = view(shapeAfter({ type: 'setPenalty', penalty: 'lasso' }, { type: 'setAlpha', alpha: 0.3 }));
    expect(half.solution.x).toBeCloseTo(SHAPE_BEST.x - 0.3, 12);
    expect(half.solution.y).toBeCloseTo(SHAPE_BEST.y - 0.3, 12);
    expect(half.zeroCount).toBe(0);

    const corner = view(shapeAfter({ type: 'setPenalty', penalty: 'lasso' }, { type: 'setAlpha', alpha: 1 }));
    expect(corner.solution).toEqual({ x: SHAPE_BEST.x - 1, y: 0 });
    expect(corner.zeroCount).toBe(1);
  });

  test('the region is a circle for ridge and a diamond for lasso, and the answer lies on its edge', () => {
    const ridge = view(shapeAfter({ type: 'setPenalty', penalty: 'ridge' }, { type: 'setAlpha', alpha: 1 }));
    const radius = Math.hypot(ridge.solution.x, ridge.solution.y);
    for (const p of ridge.region) expect(Math.hypot(p.x, p.y)).toBeCloseTo(radius, 9);

    const lasso = view(shapeAfter({ type: 'setPenalty', penalty: 'lasso' }, { type: 'setAlpha', alpha: 0.3 }));
    const budget = Math.abs(lasso.solution.x) + Math.abs(lasso.solution.y);
    for (const p of lasso.region) expect(Math.abs(p.x) + Math.abs(p.y)).toBeCloseTo(budget, 9);
    expect(lasso.region).toHaveLength(5); // four corners, and back to the first
  });

  test('the loss ring through the answer is a circle around the lowest point', () => {
    const v = view(shapeAfter({ type: 'setPenalty', penalty: 'lasso' }, { type: 'setAlpha', alpha: 1 }));
    const radius = Math.hypot(v.solution.x - SHAPE_BEST.x, v.solution.y - SHAPE_BEST.y);
    for (const p of v.lossRing) expect(Math.hypot(p.x - SHAPE_BEST.x, p.y - SHAPE_BEST.y)).toBeCloseTo(radius, 9);
  });

  test('the strength stays between 0 and its largest value, and a huge lasso strength gives (0, 0)', () => {
    expect(shapeAfter({ type: 'setAlpha', alpha: -3 }).alpha).toBe(0);
    const v = view(shapeAfter({ type: 'setPenalty', penalty: 'lasso' }, { type: 'setAlpha', alpha: 99 }));
    expect(v.solution).toEqual({ x: 0, y: 0 });
    expect(v.zeroCount).toBe(2);
    expect(v.region.every((p) => Number.isFinite(p.x) && Number.isFinite(p.y))).toBe(true);
  });
});
