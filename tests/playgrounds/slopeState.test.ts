import { describe, expect, test } from 'vitest';
import { CURVES, INITIAL, X_RANGE, reduce, view, type Action, type State } from '../../src/playgrounds/slopeState';

const slopeAfter = (...actions: Action[]): State => actions.reduce(reduce, INITIAL);

describe('slope of a curve', () => {
  test('each curve has a formula for its slope that matches a numerical slope', () => {
    for (const curve of Object.values(CURVES)) {
      for (const x of [-2, -0.5, 0.3, 1.7]) {
        const h = 1e-6;
        expect(curve.slope(x)).toBeCloseTo((curve.f(x + h) - curve.f(x - h)) / (2 * h), 5);
      }
    }
  });

  test('for y = x squared at x = 1, a second point 1 further gives a slope of 3', () => {
    const v = view(slopeAfter({ type: 'setCurve', curve: 'square' }, { type: 'setX', x: 1 }, { type: 'setGap', gap: 1 }));
    expect(v.point).toEqual({ x: 1, y: 1 });
    expect(v.second).toEqual({ x: 2, y: 4 });
    expect(v.secantSlope).toBeCloseTo(3, 12);
    expect(v.trueSlope).toBe(2);
  });

  test('the closer the second point, the closer the slope gets to the true slope of 2', () => {
    const slopeWithGap = (gap: number) =>
      view(slopeAfter({ type: 'setCurve', curve: 'square' }, { type: 'setX', x: 1 }, { type: 'setGap', gap })).secantSlope;
    expect(slopeWithGap(0.5)).toBeCloseTo(2.5, 12);
    expect(slopeWithGap(0.1)).toBeCloseTo(2.1, 12);
    expect(slopeWithGap(0.01)).toBeCloseTo(2.01, 10);
  });

  test('both lines pass through the chosen point', () => {
    const v = view(slopeAfter({ type: 'setX', x: 1.3 }));
    for (const line of [v.secantLine, v.tangentLine]) expect(line.w * v.point.x + line.b).toBeCloseTo(v.point.y, 10);
    expect(v.tangentLine.w).toBe(v.trueSlope);
    expect(v.secantLine.w).toBe(v.secantSlope);
  });

  test('says whether the curve goes up, goes down or is flat at the point', () => {
    const at = (x: number) => view(slopeAfter({ type: 'setCurve', curve: 'square' }, { type: 'setX', x })).direction;
    expect(at(1.5)).toBe('up');
    expect(at(-1.5)).toBe('down');
    expect(at(0)).toBe('flat');
  });

  test('the point stays on the graph and the gap never reaches zero', () => {
    expect(slopeAfter({ type: 'setX', x: 99 }).x).toBe(X_RANGE[1]);
    expect(slopeAfter({ type: 'setX', x: -99 }).x).toBe(X_RANGE[0]);
    expect(slopeAfter({ type: 'setGap', gap: 0 }).gap).toBeGreaterThan(0);
    expect(Number.isFinite(view(slopeAfter({ type: 'setGap', gap: 0 })).secantSlope)).toBe(true);
  });

  test('the curve is drawn across the whole graph with finite values', () => {
    const v = view(INITIAL);
    expect(v.curve[0].x).toBe(X_RANGE[0]);
    expect(v.curve[v.curve.length - 1].x).toBe(X_RANGE[1]);
    expect(v.curve.every((p) => Number.isFinite(p.y))).toBe(true);
  });

  test('reset brings back the first state', () => {
    expect(reduce(slopeAfter({ type: 'setX', x: 2 }, { type: 'setCurve', curve: 'wave' }), { type: 'reset' })).toEqual(INITIAL);
  });
});

describe('nothing that a "Try this" step points at is drawn outside the graph', () => {

  test('the whole curve and the chosen point fit on the slope graph, for every curve', () => {
    for (const curve of Object.keys(CURVES) as (keyof typeof CURVES)[]) {
      for (const x of [X_RANGE[0], 0, X_RANGE[1]]) {
        const v = view({ curve, x, gap: 1 });
        expect(v.curve.every((p) => p.y >= v.yDomain[0] && p.y <= v.yDomain[1]), curve).toBe(true);
        expect(v.point.y >= v.yDomain[0] && v.point.y <= v.yDomain[1], curve).toBe(true);
      }
    }
  });

  test('a second point that falls outside the graph is not drawn', () => {
    expect(view(INITIAL).isSecondVisible).toBe(true);
    expect(view({ curve: 'square', x: 3, gap: 1 }).isSecondVisible).toBe(false); // it would be at (4, 16)
    expect(view({ curve: 'cubic', x: 2.5, gap: 1 }).isSecondVisible).toBe(false);
  });
});
