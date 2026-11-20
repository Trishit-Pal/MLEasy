import { describe, expect, test } from 'vitest';
import braking from '../../src/data/datasets/braking.json';
import { fitExact } from '../../src/ml/linearRegression';
import { plainCoefficients, polyFit, polyPredict } from '../../src/ml/polynomial';
import { INITIAL, MAX_ADDED, MAX_DEGREE, SQUARE_UNIT, featureSpace, reduce, view, type Action, type State } from '../../src/playgrounds/polynomialState';
import fixture from '../fixtures/regression.json';

function after(...actions: Action[]): State {
  return actions.reduce(reduce, INITIAL);
}

describe('plainCoefficients: the curve written for the real x (not the squeezed one)', () => {
  test.each([1, 2, 3])('degree %i equals NumPy polyfit on the stopping-distance data', (degree) => {
    const plain = plainCoefficients(polyFit(braking, degree)!);
    const expected = fixture.braking[String(degree) as '1' | '2' | '3'].coefficients;
    expect(plain).toHaveLength(degree + 1);
    plain.forEach((value, power) => expect(Math.abs(value - expected[power])).toBeLessThan(1e-3 * Math.max(1e-3, Math.abs(expected[power]))));
  });

  test('gives the same predictions as the fitted model', () => {
    const model = polyFit(braking, 4)!;
    const plain = plainCoefficients(model);
    for (const x of [10, 55.5, 110]) {
      const direct = plain.reduce((sum, c, power) => sum + c * x ** power, 0);
      expect(direct).toBeCloseTo(polyPredict(model, x), 6);
    }
  });

  test('a flat model (all x the same) has one coefficient', () => {
    const plain = plainCoefficients(polyFit([{ x: 2, y: 1 }, { x: 2, y: 3 }], 3)!);
    expect(plain).toHaveLength(1);
    expect(plain[0]).toBeCloseTo(2, 12);
  });
});

describe('the polynomial regression playground', () => {
  test('starts with the stopping-distance data and a degree 2 curve that fits better than a straight line', () => {
    const v = view(INITIAL);
    expect(INITIAL).toMatchObject({ dataId: 'braking', degree: 2 });
    expect(v.points).toHaveLength(24);
    expect(v.usedDegree).toBe(2);
    expect(v.loss!).toBeCloseTo(fixture.braking['2'].loss, 3);
    expect(v.lineLoss!).toBeCloseTo(fixture.braking['1'].loss, 3);
    expect(v.loss!).toBeLessThan(v.lineLoss!);
    expect(v.message).toBeNull();
  });

  test('degree 1 is ordinary linear regression', () => {
    const v = view(after({ type: 'setDegree', degree: 1 }, { type: 'setProbe', x: 80 }));
    const line = fitExact(braking)!;
    expect(v.prediction!).toBeCloseTo(line.w * 80 + line.b, 8);
  });

  test('the formula is written with plain numbers for degrees 1 to 3, and left out above that', () => {
    expect(view(INITIAL).formula).toBe('y = 3 + 0.214·x + 0.0058·x²');
    expect(view(after({ type: 'setDegree', degree: 1 })).formula).toBe('y = −11.9 + 0.903·x');
    expect(view(after({ type: 'setDegree', degree: 3 })).formula).toBe('y = 5.89 − 0.0123·x + 0.0103·x² − 0.000025·x³');
    expect(view(after({ type: 'setDegree', degree: 4 })).formula).toBeNull();
  });

  test('the degree stays between 1 and the largest allowed', () => {
    expect(after({ type: 'setDegree', degree: 0 }).degree).toBe(1);
    expect(after({ type: 'setDegree', degree: 99 }).degree).toBe(MAX_DEGREE);
    expect(after({ type: 'setDegree', degree: 2.6 }).degree).toBe(3);
  });

  test('the prediction for a new input follows the curve, and the input stays on the graph', () => {
    const v = view(after({ type: 'setProbe', x: 130 }));
    expect(v.prediction!).toBeCloseTo(fixture.braking['2'].at130, 2);
    expect(v.isOutsideData).toBe(true);
    expect(view(after({ type: 'setProbe', x: 60 })).isOutsideData).toBe(false);
    const far = after({ type: 'setProbe', x: 9999 });
    expect(far.probeX).toBe(view(far).xDomain[1]);
  });

  test('a very flexible curve never hands wild or non-finite numbers to the graph', () => {
    const v = view(after({ type: 'setDegree', degree: MAX_DEGREE }));
    const span = v.yDomain[1] - v.yDomain[0];
    expect(v.curve.length).toBeGreaterThan(50);
    for (const p of v.curve) {
      expect(Number.isFinite(p.y)).toBe(true);
      expect(p.y).toBeGreaterThanOrEqual(v.yDomain[0] - span);
      expect(p.y).toBeLessThanOrEqual(v.yDomain[1] + span);
    }
  });

  describe('"my own points" starts empty', () => {
    const own = after({ type: 'setData', dataId: 'own' });

    test('no points: a message, no curve, no numbers', () => {
      const v = view(own);
      expect(v.points).toHaveLength(0);
      expect(v.curve).toEqual([]);
      expect(v.loss).toBeNull();
      expect(v.prediction).toBeNull();
      expect(v.formula).toBeNull();
      expect(v.message?.text).toContain('Click on the graph');
    });

    test('with 3 points a degree 5 curve is cut down to degree 2, the page says so, and the curve passes through every point', () => {
      const state = [{ x: 2, y: 3 }, { x: 5, y: 8 }, { x: 8, y: 4 }].reduce((s, p) => reduce(s, { type: 'addPoint', p }), reduce(own, { type: 'setDegree', degree: 5 }));
      const v = view(state);
      expect(v.usedDegree).toBe(2);
      expect(v.message?.text).toBe('With 3 different x values the degree cannot be higher than 2, so degree 2 is used.');
      expect(v.loss!).toBeLessThan(1e-12);
    });

    test('points that all share one x value get a flat line and an explanation', () => {
      const state = [{ x: 4, y: 3 }, { x: 4, y: 7 }].reduce((s, p) => reduce(s, { type: 'addPoint', p }), own);
      const v = view(state);
      expect(v.usedDegree).toBe(0);
      expect(v.message?.text).toContain('same x');
      expect(v.prediction!).toBeCloseTo(5, 12);
    });
  });

  test('clicked points are kept on the graph and stop at the limit; a dragged point moves', () => {
    const clicked = after({ type: 'addPoint', p: { x: -50, y: 9999 } });
    const v = view(clicked);
    expect(v.points.at(-1)).toMatchObject({ x: v.xDomain[0], y: v.yDomain[1], kind: 'added' });

    let state = INITIAL;
    for (let i = 0; i < MAX_ADDED + 20; i++) state = reduce(state, { type: 'addPoint', p: { x: 50, y: 50 } });
    expect(view(state).points).toHaveLength(24 + MAX_ADDED);

    const moved = view(after({ type: 'movePoint', index: 0, p: { x: 100, y: 20 } }));
    expect(moved.points[0]).toMatchObject({ x: 100, y: 20 });
    expect(moved.loss!).toBeGreaterThan(view(INITIAL).loss!);
    expect(after({ type: 'movePoint', index: 500, p: { x: 1, y: 1 } })).toBe(INITIAL);
  });

  test('an uploaded file is used with axes that fit it, and removing it brings the built-in data back', () => {
    const csv = { points: [{ x: 1000, y: 5 }, { x: 2000, y: 9 }, { x: 3000, y: 30 }], xName: 'area', yName: 'price' };
    const v = view(after({ type: 'setCsv', csv }));
    expect(v.points).toHaveLength(3);
    expect(v.xLabel).toBe('area');
    expect(v.yLabel).toBe('price');
    expect(v.xDomain[0]).toBeLessThan(1000);
    expect(v.xDomain[1]).toBeGreaterThan(3000);
    expect(view(after({ type: 'setCsv', csv }, { type: 'setCsv', csv: null })).points).toHaveLength(24);
  });

  test('changing the data forgets clicked points, and reset brings back the first state', () => {
    const state = after({ type: 'addPoint', p: { x: 50, y: 50 } }, { type: 'setDegree', degree: 7 }, { type: 'setData', dataId: 'wave' });
    expect(state.added).toEqual([]);
    expect(state.degree).toBe(7);
    expect(view(state).points).toHaveLength(40);
    expect(reduce(state, { type: 'reset' })).toEqual(INITIAL);
  });
});

describe('the 3D picture: a curve in x is a flat plane over the two new inputs x and x² (shown as x² ÷ 100)', () => {
  const space = featureSpace();
  const model = polyFit(braking, 2)!;

  test('every data point sits at (x, x² ÷ 100, y), so that the three axes have numbers of a similar size', () => {
    expect(space.points).toHaveLength(24);
    space.points.forEach((p, i) => expect(p).toEqual({ x: braking[i].x, y: braking[i].x ** 2 / SQUARE_UNIT, z: braking[i].y }));
    expect(Math.max(...space.y)).toBeLessThan(2 * Math.max(...space.x));
  });

  test('the surface is flat: its height is a0 + a1·(first input) + a2·(second input)', () => {
    const [a0, a1, a2] = plainCoefficients(model);
    space.y.forEach((second, i) => space.x.forEach((first, j) => expect(space.z[i][j]).toBeCloseTo(a0 + a1 * first + a2 * SQUARE_UNIT * second, 9)));
    // flat means: equal steps along an axis change the height by equal amounts
    expect(space.z[0][2] - space.z[0][1]).toBeCloseTo(space.z[0][1] - space.z[0][0], 9);
  });

  test('a straight-line model is a plane that does not change along the second input', () => {
    const flat = featureSpace(1);
    flat.z.forEach((row) => expect(row).toEqual(flat.z[0]));
    expect(flat.z[0][1]).not.toBe(flat.z[0][0]);
  });

  test('the fitted curve lies on the plane, above the path (x, x²)', () => {
    space.curve.x.forEach((x, i) => {
      expect(space.curve.y[i]).toBeCloseTo((x * x) / SQUARE_UNIT, 9);
      expect(space.curve.z[i]).toBeCloseTo(polyPredict(model, x), 6);
    });
  });
});

describe('a file where many rows share the same x (for example whole hours)', () => {
  // 20 rows: x = 1..5, four times each
  const rows = [1, 2, 3, 4, 5].flatMap((x) => [0, 1, 2, 3].map((k) => ({ x, y: 40 + 8 * x + 3 * Math.sin(7 * x + k) + k })));
  const withFile = (degree: number) => view(after({ type: 'setCsv', csv: { points: rows, xName: 'hours', yName: 'score' } }, { type: 'setDegree', degree }));

  test('the degree is limited by the number of different x values, not by the number of rows', () => {
    expect(polyFit(rows, 10)!.degree).toBe(4);
    const v = withFile(10);
    expect(v.usedDegree).toBe(4);
    expect(v.message?.text).toBe('With 5 different x values the degree cannot be higher than 4, so degree 4 is used.');
  });

  test('a higher degree never fits the points worse, and no number on the page explodes', () => {
    let before = Infinity;
    for (let degree = 1; degree <= MAX_DEGREE; degree++) {
      const v = withFile(degree);
      expect(v.loss!, `degree ${degree}`).toBeLessThanOrEqual(before + 1e-9);
      before = v.loss!;
      expect(Math.abs(v.prediction!)).toBeLessThan(1000);
      for (const p of v.curve.filter((point) => point.x >= 1 && point.x <= 5)) expect(p.y > 0 && p.y < 200).toBe(true);
    }
  });

  test('two clicked points on one x plus a third: the curve is a line, and the formula has no huge numbers', () => {
    const own = [{ x: 2, y: 3 }, { x: 2, y: 5 }, { x: 6, y: 8 }].reduce((s, p) => reduce(s, { type: 'addPoint', p }), after({ type: 'setData', dataId: 'own' }, { type: 'setDegree', degree: 3 }));
    const v = view(own);
    expect(v.usedDegree).toBe(1);
    expect(v.formula).toBe('y = 2 + 1·x');
  });
});

describe('the formula never shows rounding noise or a wrong sentence', () => {
  test('points that lie exactly on y = 2x give clean zeros, not numbers like 0.00000000000000098', () => {
    const line = [1, 2, 3, 4, 5].map((x) => ({ x, y: 2 * x }));
    const v = view(after({ type: 'setCsv', csv: { points: line, xName: 'x', yName: 'y' } }));
    expect(v.formula).toBe('y = 0 + 2·x + 0·x²');
  });

  test('one point, or points that share one x, give the formula of a flat line', () => {
    const one = view(reduce(after({ type: 'setData', dataId: 'own' }), { type: 'addPoint', p: { x: 4, y: 6 } }));
    expect(one.usedDegree).toBe(0);
    expect(one.formula).toBe('y = 6');
  });
});
