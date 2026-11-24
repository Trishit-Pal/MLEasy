import { describe, expect, test } from 'vitest';
import { BINS_RANGE, INITIAL, reduce, view } from '../../src/playgrounds/binsState';

describe('the search with bins', () => {
  test('8 bins: 7 places are tried instead of 29, and the best of them is close to the exact best', () => {
    const v = view(INITIAL);
    expect(INITIAL.bins).toBe(8);
    expect(v.bars).toHaveLength(7);
    expect(v.tried).toBe(7);
    expect(v.exactTried).toBe(29);
    expect(v.curve).toHaveLength(29);
    expect(v.best.gain).toBeLessThanOrEqual(v.exactBest.gain);
    expect(v.best.gain).toBeGreaterThan(v.exactBest.gain * 0.9);
    expect(v.gainTop).toBeGreaterThanOrEqual(v.exactBest.gain);
  });

  test('exactly one bar is marked as the best one, and it is the tallest', () => {
    const v = view(INITIAL);
    const marked = v.bars.filter((bar) => !bar.faint);
    expect(marked).toHaveLength(1);
    expect(marked[0].height).toBe(Math.max(...v.bars.map((bar) => bar.height)));
    expect(marked[0].x).toBeCloseTo(v.best.threshold, 12);
  });

  test('the curve of the exact search runs from left to right and never has a NaN', () => {
    const v = view(INITIAL);
    for (let i = 1; i < v.curve.length; i++) expect(v.curve[i].x).toBeGreaterThan(v.curve[i - 1].x);
    expect(v.curve.every((p) => Number.isFinite(p.y) && p.y >= 0)).toBe(true);
  });

  test('with 30 bins (as many as points) the search with bins is the exact search', () => {
    const v = view(reduce(INITIAL, { type: 'setBins', bins: 30 }));
    expect(v.tried).toBe(29);
    expect(v.best).toEqual(v.exactBest);
  });

  test('the number of bins stays between 2 and 30, and Reset brings back 8', () => {
    expect(reduce(INITIAL, { type: 'setBins', bins: 0 }).bins).toBe(BINS_RANGE[0]);
    expect(reduce(INITIAL, { type: 'setBins', bins: 999 }).bins).toBe(BINS_RANGE[1]);
    expect(reduce(INITIAL, { type: 'setBins', bins: NaN })).toEqual(INITIAL);
    expect(reduce(reduce(INITIAL, { type: 'setBins', bins: 4 }), { type: 'reset' })).toEqual(INITIAL);
    expect(view(reduce(INITIAL, { type: 'setBins', bins: 2 })).bars).toHaveLength(1);
  });
});
