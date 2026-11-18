import { describe, expect, test } from 'vitest';
import { SURFACES } from '../../src/ml/surfaces';
import {
  CURVES,
  GRADIENT_INITIAL,
  MAX_TRAIL,
  SLOPE_INITIAL,
  X_RANGE,
  gradientView,
  reduceGradient,
  reduceSlope,
  slopeView,
  type GradientAction,
  type GradientState,
  type SlopeAction,
  type SlopeState,
} from '../../src/playgrounds/calculusState';

const slopeAfter = (...actions: SlopeAction[]): SlopeState => actions.reduce(reduceSlope, SLOPE_INITIAL);
const gradientAfter = (...actions: GradientAction[]): GradientState => actions.reduce(reduceGradient, GRADIENT_INITIAL);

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
    const v = slopeView(slopeAfter({ type: 'setCurve', curve: 'square' }, { type: 'setX', x: 1 }, { type: 'setGap', gap: 1 }));
    expect(v.point).toEqual({ x: 1, y: 1 });
    expect(v.second).toEqual({ x: 2, y: 4 });
    expect(v.secantSlope).toBeCloseTo(3, 12);
    expect(v.trueSlope).toBe(2);
  });

  test('the closer the second point, the closer the slope gets to the true slope of 2', () => {
    const slopeWithGap = (gap: number) =>
      slopeView(slopeAfter({ type: 'setCurve', curve: 'square' }, { type: 'setX', x: 1 }, { type: 'setGap', gap })).secantSlope;
    expect(slopeWithGap(0.5)).toBeCloseTo(2.5, 12);
    expect(slopeWithGap(0.1)).toBeCloseTo(2.1, 12);
    expect(slopeWithGap(0.01)).toBeCloseTo(2.01, 10);
  });

  test('both lines pass through the chosen point', () => {
    const v = slopeView(slopeAfter({ type: 'setX', x: 1.3 }));
    for (const line of [v.secantLine, v.tangentLine]) expect(line.w * v.point.x + line.b).toBeCloseTo(v.point.y, 10);
    expect(v.tangentLine.w).toBe(v.trueSlope);
    expect(v.secantLine.w).toBe(v.secantSlope);
  });

  test('says whether the curve goes up, goes down or is flat at the point', () => {
    const at = (x: number) => slopeView(slopeAfter({ type: 'setCurve', curve: 'square' }, { type: 'setX', x })).direction;
    expect(at(1.5)).toBe('up');
    expect(at(-1.5)).toBe('down');
    expect(at(0)).toBe('flat');
  });

  test('the point stays on the graph and the gap never reaches zero', () => {
    expect(slopeAfter({ type: 'setX', x: 99 }).x).toBe(X_RANGE[1]);
    expect(slopeAfter({ type: 'setX', x: -99 }).x).toBe(X_RANGE[0]);
    expect(slopeAfter({ type: 'setGap', gap: 0 }).gap).toBeGreaterThan(0);
    expect(Number.isFinite(slopeView(slopeAfter({ type: 'setGap', gap: 0 })).secantSlope)).toBe(true);
  });

  test('the curve is drawn across the whole graph with finite values', () => {
    const v = slopeView(SLOPE_INITIAL);
    expect(v.curve[0].x).toBe(X_RANGE[0]);
    expect(v.curve[v.curve.length - 1].x).toBe(X_RANGE[1]);
    expect(v.curve.every((p) => Number.isFinite(p.y))).toBe(true);
  });

  test('reset brings back the first state', () => {
    expect(reduceSlope(slopeAfter({ type: 'setX', x: 2 }, { type: 'setCurve', curve: 'wave' }), { type: 'reset' })).toEqual(SLOPE_INITIAL);
  });
});

describe('gradient of a surface', () => {
  test('the gradient at the starting point of the bowl is (2x, 2y)', () => {
    const v = gradientView(GRADIENT_INITIAL);
    const { x, y } = GRADIENT_INITIAL.p;
    expect(v.gradient).toEqual({ x: 2 * x, y: 2 * y });
    expect(v.height).toBe(x * x + y * y);
  });

  test('the uphill arrow starts at the point and points along the gradient; the downhill arrow points the other way', () => {
    const v = gradientView(GRADIENT_INITIAL);
    const up = { x: v.uphill.to.x - v.uphill.from.x, y: v.uphill.to.y - v.uphill.from.y };
    const down = { x: v.downhill.to.x - v.downhill.from.x, y: v.downhill.to.y - v.downhill.from.y };
    expect(v.uphill.from).toEqual(GRADIENT_INITIAL.p);
    expect(up.x * v.gradient.y - up.y * v.gradient.x).toBeCloseTo(0, 10); // same direction as the gradient
    expect(up.x * v.gradient.x + up.y * v.gradient.y).toBeGreaterThan(0);
    expect(down.x).toBeCloseTo(-up.x, 10);
    expect(down.y).toBeCloseTo(-up.y, 10);
  });

  test('one step downhill lowers the height and adds to the trail', () => {
    const stepped = gradientAfter({ type: 'step' });
    expect(gradientView(stepped).height).toBeLessThan(gradientView(GRADIENT_INITIAL).height);
    expect(stepped.trail).toEqual([GRADIENT_INITIAL.p]);
    const { p, stepSize } = GRADIENT_INITIAL;
    expect(stepped.p.x).toBeCloseTo(p.x - stepSize * 2 * p.x, 12);
    expect(stepped.p.y).toBeCloseTo(p.y - stepSize * 2 * p.y, 12);
  });

  test('many steps end at the lowest point, where the gradient is zero', () => {
    let state = GRADIENT_INITIAL;
    for (let i = 0; i < 80; i++) state = reduceGradient(state, { type: 'step' });
    const v = gradientView(state);
    expect(v.height).toBeLessThan(1e-6);
    expect(Math.hypot(v.gradient.x, v.gradient.y)).toBeLessThan(1e-2);
    expect(v.isFlat).toBe(true);
  });

  test('the trail never grows past its limit', () => {
    let state = GRADIENT_INITIAL;
    for (let i = 0; i < MAX_TRAIL + 50; i++) state = reduceGradient(state, { type: 'step' });
    expect(state.trail.length).toBeLessThanOrEqual(MAX_TRAIL);
  });

  test('moving the point by hand clears the trail and keeps the point on the map', () => {
    const moved = gradientAfter({ type: 'step' }, { type: 'move', p: { x: 99, y: -99 } });
    expect(moved.trail).toEqual([]);
    expect(moved.p).toEqual({ x: SURFACES.bowl.xDomain[1], y: SURFACES.bowl.yDomain[0] });
  });

  test('a step never leaves the map, even with the biggest step size on the steep valley', () => {
    let state = gradientAfter({ type: 'setSurface', surface: 'valley' }, { type: 'setStepSize', stepSize: 0.3 });
    for (let i = 0; i < 30; i++) state = reduceGradient(state, { type: 'step' });
    const surface = SURFACES.valley;
    expect(state.p.x).toBeGreaterThanOrEqual(surface.xDomain[0]);
    expect(state.p.x).toBeLessThanOrEqual(surface.xDomain[1]);
    expect(state.p.y).toBeGreaterThanOrEqual(surface.yDomain[0]);
    expect(state.p.y).toBeLessThanOrEqual(surface.yDomain[1]);
    expect(Number.isFinite(gradientView(state).height)).toBe(true);
  });

  test('picking another surface starts again at that surface\'s start', () => {
    const state = gradientAfter({ type: 'step' }, { type: 'setSurface', surface: 'valley' });
    expect(state.p).toEqual(SURFACES.valley.start);
    expect(state.trail).toEqual([]);
  });

  test('reset brings back the first state', () => {
    expect(reduceGradient(gradientAfter({ type: 'step' }, { type: 'setStepSize', stepSize: 0.2 }), { type: 'reset' })).toEqual(GRADIENT_INITIAL);
  });
});

describe('nothing that a "Try this" step points at is drawn outside the graph', () => {
  test('both gradient arrows always end inside the map, also in the narrow valley', () => {
    for (const surface of ['bowl', 'valley'] as const) {
      const { xDomain, yDomain } = SURFACES[surface];
      let state = reduceGradient(GRADIENT_INITIAL, { type: 'setSurface', surface });
      for (let step = 0; step < 12; step++) {
        const v = gradientView(state);
        for (const arrow of [v.uphill, v.downhill]) {
          expect(arrow.to.x >= xDomain[0] && arrow.to.x <= xDomain[1], `${surface} step ${step} x ${arrow.to.x}`).toBe(true);
          expect(arrow.to.y >= yDomain[0] && arrow.to.y <= yDomain[1], `${surface} step ${step} y ${arrow.to.y}`).toBe(true);
        }
        state = reduceGradient(state, { type: 'step' });
      }
    }
  });

  test('a shortened arrow still points along the gradient and still has a visible length', () => {
    const state = reduceGradient(GRADIENT_INITIAL, { type: 'setSurface', surface: 'valley' });
    const v = gradientView(state);
    const reach = { x: v.uphill.to.x - state.p.x, y: v.uphill.to.y - state.p.y };
    expect(reach.x * v.gradient.y - reach.y * v.gradient.x).toBeCloseTo(0, 9); // same direction: no turn between the two
    expect(reach.x * v.gradient.x + reach.y * v.gradient.y).toBeGreaterThan(0);
    expect(Math.hypot(reach.x, reach.y)).toBeGreaterThan(0.5);
  });

  test('the whole curve and the chosen point fit on the slope graph, for every curve', () => {
    for (const curve of Object.keys(CURVES) as (keyof typeof CURVES)[]) {
      for (const x of [X_RANGE[0], 0, X_RANGE[1]]) {
        const v = slopeView({ curve, x, gap: 1 });
        expect(v.curve.every((p) => p.y >= v.yDomain[0] && p.y <= v.yDomain[1]), curve).toBe(true);
        expect(v.point.y >= v.yDomain[0] && v.point.y <= v.yDomain[1], curve).toBe(true);
      }
    }
  });

  test('a second point that falls outside the graph is not drawn', () => {
    expect(slopeView(SLOPE_INITIAL).isSecondVisible).toBe(true);
    expect(slopeView({ curve: 'square', x: 3, gap: 1 }).isSecondVisible).toBe(false); // it would be at (4, 16)
    expect(slopeView({ curve: 'cubic', x: 2.5, gap: 1 }).isSecondVisible).toBe(false);
  });
});
