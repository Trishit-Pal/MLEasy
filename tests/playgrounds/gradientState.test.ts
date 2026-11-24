import { describe, expect, test } from 'vitest';
import { SURFACES } from '../../src/ml/surfaces';
import { INITIAL, MAX_TRAIL, reduce, view, type Action, type State } from '../../src/playgrounds/gradientState';

const gradientAfter = (...actions: Action[]): State => actions.reduce(reduce, INITIAL);

describe('gradient of a surface', () => {
  test('the gradient at the starting point of the bowl is (2x, 2y)', () => {
    const v = view(INITIAL);
    const { x, y } = INITIAL.p;
    expect(v.gradient).toEqual({ x: 2 * x, y: 2 * y });
    expect(v.height).toBe(x * x + y * y);
  });

  test('the uphill arrow starts at the point and points along the gradient; the downhill arrow points the other way', () => {
    const v = view(INITIAL);
    const up = { x: v.uphill.to.x - v.uphill.from.x, y: v.uphill.to.y - v.uphill.from.y };
    const down = { x: v.downhill.to.x - v.downhill.from.x, y: v.downhill.to.y - v.downhill.from.y };
    expect(v.uphill.from).toEqual(INITIAL.p);
    expect(up.x * v.gradient.y - up.y * v.gradient.x).toBeCloseTo(0, 10); // same direction as the gradient
    expect(up.x * v.gradient.x + up.y * v.gradient.y).toBeGreaterThan(0);
    expect(down.x).toBeCloseTo(-up.x, 10);
    expect(down.y).toBeCloseTo(-up.y, 10);
  });

  test('one step downhill lowers the height and adds to the trail', () => {
    const stepped = gradientAfter({ type: 'step' });
    expect(view(stepped).height).toBeLessThan(view(INITIAL).height);
    expect(stepped.trail).toEqual([INITIAL.p]);
    const { p, stepSize } = INITIAL;
    expect(stepped.p.x).toBeCloseTo(p.x - stepSize * 2 * p.x, 12);
    expect(stepped.p.y).toBeCloseTo(p.y - stepSize * 2 * p.y, 12);
  });

  test('many steps end at the lowest point, where the gradient is zero', () => {
    let state = INITIAL;
    for (let i = 0; i < 80; i++) state = reduce(state, { type: 'step' });
    const v = view(state);
    expect(v.height).toBeLessThan(1e-6);
    expect(Math.hypot(v.gradient.x, v.gradient.y)).toBeLessThan(1e-2);
    expect(v.isFlat).toBe(true);
  });

  test('the trail never grows past its limit', () => {
    let state = INITIAL;
    for (let i = 0; i < MAX_TRAIL + 50; i++) state = reduce(state, { type: 'step' });
    expect(state.trail.length).toBeLessThanOrEqual(MAX_TRAIL);
  });

  test('moving the point by hand clears the trail and keeps the point on the map', () => {
    const moved = gradientAfter({ type: 'step' }, { type: 'move', p: { x: 99, y: -99 } });
    expect(moved.trail).toEqual([]);
    expect(moved.p).toEqual({ x: SURFACES.bowl.xDomain[1], y: SURFACES.bowl.yDomain[0] });
  });

  test('a step never leaves the map, even with the biggest step size on the steep valley', () => {
    let state = gradientAfter({ type: 'setSurface', surface: 'valley' }, { type: 'setStepSize', stepSize: 0.3 });
    for (let i = 0; i < 30; i++) state = reduce(state, { type: 'step' });
    const surface = SURFACES.valley;
    expect(state.p.x).toBeGreaterThanOrEqual(surface.xDomain[0]);
    expect(state.p.x).toBeLessThanOrEqual(surface.xDomain[1]);
    expect(state.p.y).toBeGreaterThanOrEqual(surface.yDomain[0]);
    expect(state.p.y).toBeLessThanOrEqual(surface.yDomain[1]);
    expect(Number.isFinite(view(state).height)).toBe(true);
  });

  test('picking another surface starts again at that surface\'s start', () => {
    const state = gradientAfter({ type: 'step' }, { type: 'setSurface', surface: 'valley' });
    expect(state.p).toEqual(SURFACES.valley.start);
    expect(state.trail).toEqual([]);
  });

  test('reset brings back the first state', () => {
    expect(reduce(gradientAfter({ type: 'step' }, { type: 'setStepSize', stepSize: 0.2 }), { type: 'reset' })).toEqual(INITIAL);
  });
});

describe('nothing that a "Try this" step points at is drawn outside the graph', () => {
  test('both gradient arrows always end inside the map, also in the narrow valley', () => {
    for (const surface of ['bowl', 'valley'] as const) {
      const { xDomain, yDomain } = SURFACES[surface];
      let state = reduce(INITIAL, { type: 'setSurface', surface });
      for (let step = 0; step < 12; step++) {
        const v = view(state);
        for (const arrow of [v.uphill, v.downhill]) {
          expect(arrow.to.x >= xDomain[0] && arrow.to.x <= xDomain[1], `${surface} step ${step} x ${arrow.to.x}`).toBe(true);
          expect(arrow.to.y >= yDomain[0] && arrow.to.y <= yDomain[1], `${surface} step ${step} y ${arrow.to.y}`).toBe(true);
        }
        state = reduce(state, { type: 'step' });
      }
    }
  });

  test('a shortened arrow still points along the gradient and still has a visible length', () => {
    const state = reduce(INITIAL, { type: 'setSurface', surface: 'valley' });
    const v = view(state);
    const reach = { x: v.uphill.to.x - state.p.x, y: v.uphill.to.y - state.p.y };
    expect(reach.x * v.gradient.y - reach.y * v.gradient.x).toBeCloseTo(0, 9); // same direction: no turn between the two
    expect(reach.x * v.gradient.x + reach.y * v.gradient.y).toBeGreaterThan(0);
    expect(Math.hypot(reach.x, reach.y)).toBeGreaterThan(0.5);
  });
});

describe('the drawing data of the gradient playground', () => {
  // pinned from the code that built these in the component, before it moved into view()
  const drawn = (state: State) => {
    const { trail, path3d, arrows } = view(state);
    return { path3d, trail, arrows };
  };

  test('at the start of the bowl', () => {
    expect(drawn(INITIAL)).toMatchInlineSnapshot(`
      {
        "arrows": [
          {
            "from": {
              "x": -4,
              "y": 3,
            },
            "id": "uphill",
            "label": "uphill",
            "series": 1,
            "to": {
              "x": -5.2,
              "y": 3.9,
            },
          },
          {
            "from": {
              "x": -4,
              "y": 3,
            },
            "id": "downhill",
            "label": "downhill",
            "series": 2,
            "to": {
              "x": -2.8,
              "y": 2.1,
            },
          },
        ],
        "path3d": [
          {
            "name": "Where the point has been",
            "series": 0,
            "x": [
              -4,
            ],
            "y": [
              3,
            ],
            "z": [
              25,
            ],
          },
        ],
        "trail": [
          {
            "id": "trail",
            "label": "Where the point has been",
            "points": [
              {
                "x": -4,
                "y": 3,
              },
            ],
            "series": 0,
            "thin": true,
          },
        ],
      }
    `);
  });

  test('after two steps downhill on the valley', () => {
    expect(drawn(gradientAfter({ type: 'setSurface', surface: 'valley' }, { type: 'step' }, { type: 'step' }))).toMatchInlineSnapshot(`
      {
        "arrows": [
          {
            "from": {
              "x": -3.6449999999999996,
              "y": 1.5,
            },
            "id": "uphill",
            "label": "uphill",
            "series": 1,
            "to": {
              "x": -3.7664999999999997,
              "y": 2.5,
            },
          },
          {
            "from": {
              "x": -3.6449999999999996,
              "y": 1.5,
            },
            "id": "downhill",
            "label": "downhill",
            "series": 2,
            "to": {
              "x": -3.464080497171516,
              "y": 0.010950594004250691,
            },
          },
        ],
        "path3d": [
          {
            "name": "Where the point has been",
            "series": 0,
            "x": [
              -4.5,
              -4.05,
              -3.6449999999999996,
            ],
            "y": [
              1.5,
              -1.5,
              1.5,
            ],
            "z": [
              32.625,
              30.70125,
              29.143012499999998,
            ],
          },
        ],
        "trail": [
          {
            "id": "trail",
            "label": "Where the point has been",
            "points": [
              {
                "x": -4.5,
                "y": 1.5,
              },
              {
                "x": -4.05,
                "y": -1.5,
              },
              {
                "x": -3.6449999999999996,
                "y": 1.5,
              },
            ],
            "series": 0,
            "thin": true,
          },
        ],
      }
    `);
  });

  test('at the lowest point of the bowl, where the ground is flat: no arrows', () => {
    expect(drawn(gradientAfter({ type: 'move', p: { x: 0, y: 0 } }))).toMatchInlineSnapshot(`
      {
        "arrows": [],
        "path3d": [
          {
            "name": "Where the point has been",
            "series": 0,
            "x": [
              0,
            ],
            "y": [
              0,
            ],
            "z": [
              0,
            ],
          },
        ],
        "trail": [
          {
            "id": "trail",
            "label": "Where the point has been",
            "points": [
              {
                "x": 0,
                "y": 0,
              },
            ],
            "series": 0,
            "thin": true,
          },
        ],
      }
    `);
  });
});
