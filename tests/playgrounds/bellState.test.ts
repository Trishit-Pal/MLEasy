import { describe, expect, test } from 'vitest';
import { probabilityBetween } from '../../src/ml/probability';
import { INITIAL, reduce, view, type Action, type State } from '../../src/playgrounds/bellState';

const bellAfter = (...actions: Action[]): State => actions.reduce(reduce, INITIAL);

describe('the bell curve playground', () => {
  test('starts with mean 0, spread 1 and the area from -1 to 1, which is about 68%', () => {
    const v = view(INITIAL);
    expect(v.probability).toBeCloseTo(0.6827, 4);
    expect(v.curve.every((p) => Number.isFinite(p.y) && p.y >= 0)).toBe(true);
    expect(v.area.length).toBeGreaterThan(10);
    expect(v.area.every((bar) => bar.x >= -1 && bar.x <= 1)).toBe(true);
  });

  test('a wider spread makes the curve lower and wider', () => {
    const narrow = view(INITIAL);
    const wide = view(bellAfter({ type: 'setSd', sd: 2 }));
    const peak = (v: typeof narrow) => Math.max(...v.curve.map((p) => p.y));
    expect(peak(wide)).toBeLessThan(peak(narrow));
    expect(wide.probability).toBeLessThan(narrow.probability); // less of the curve lies between -1 and 1
  });

  test('moving the mean slides the curve without changing its height', () => {
    const moved = view(bellAfter({ type: 'setMean', mean: 2 }));
    const peakAt = moved.curve.reduce((best, p) => (p.y > best.y ? p : best));
    expect(peakAt.x).toBeCloseTo(2, 1);
    expect(peakAt.y).toBeCloseTo(Math.max(...view(INITIAL).curve.map((p) => p.y)), 3);
  });

  test('the two bounds can cross: the area is still between the smaller and the larger', () => {
    const crossed = view(bellAfter({ type: 'setA', a: 1.5 }, { type: 'setB', b: -0.5 }));
    expect(crossed.low).toBe(-0.5);
    expect(crossed.high).toBe(1.5);
    expect(crossed.probability).toBeCloseTo(probabilityBetween(-0.5, 1.5, 0, 1), 12);
  });

  test('the spread can never be zero or negative', () => {
    expect(bellAfter({ type: 'setSd', sd: 0 }).sd).toBeGreaterThan(0);
    expect(bellAfter({ type: 'setSd', sd: -4 }).sd).toBeGreaterThan(0);
    expect(Number.isFinite(view(bellAfter({ type: 'setSd', sd: 0 })).probability)).toBe(true);
  });

  test('drawing samples adds a histogram, and the share of samples in the area is near the probability', () => {
    expect(view(INITIAL).histogram).toEqual([]);
    const v = view(bellAfter({ type: 'setSamples', samples: 2000 }));
    expect(v.histogram.length).toBeGreaterThan(10);
    expect(v.histogram.every((bar) => bar.height > 0)).toBe(true); // empty bins are not drawn
    expect(v.sampleShare).not.toBeNull();
    expect(Math.abs(v.sampleShare! - v.probability)).toBeLessThan(0.05);
  });

  test('reset brings back the first state', () => {
    expect(reduce(bellAfter({ type: 'setMean', mean: 1 }, { type: 'setSamples', samples: 500 }), { type: 'reset' })).toEqual(INITIAL);
  });
});

describe('the "spreads" buttons of the bell curve', () => {
  test.each([
    [0, 3],
    [3, 3],
    [-3, 2],
    [3, 0.3],
  ])('mean %f, spread %f: 2 spreads cover 0.954 and 3 spreads 0.997, not less because of the edge of the graph', (mean, sd) => {
    const around = (count: number) =>
      view(bellAfter({ type: 'setMean', mean }, { type: 'setSd', sd }, { type: 'setA', a: mean - count * sd }, { type: 'setB', b: mean + count * sd })).probability;
    expect(around(2)).toBeCloseTo(0.9545, 3);
    expect(around(3)).toBeCloseTo(0.9973, 3);
  });
});
