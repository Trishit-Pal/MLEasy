import { describe, expect, test } from 'vitest';
import fixture from '../fixtures/statistics.json';
import { FAR_AWAY, INITIAL, MAX_POINTS, MIN_POINTS, TRAVEL_TIMES, reduce, view, type Action, type State } from '../../src/playgrounds/describeState';

const after = (...actions: Action[]): State => actions.reduce(reduce, INITIAL);
const DIGITS = 9;

describe('the playground "One list of numbers"', () => {
  test('starts with the 9 travel times of the lesson, and its tiles agree with NumPy, SciPy and pandas', () => {
    const ref = fixture.commute;
    expect(INITIAL.values).toEqual(ref.values);
    const v = view(INITIAL);
    expect(v.mean).toBeCloseTo(ref.mean, DIGITS);
    expect(v.median).toBeCloseTo(ref.median, DIGITS);
    expect(v.range).toBeCloseTo(ref.range, DIGITS);
    expect(v.iqr).toBeCloseTo(ref.iqr, DIGITS);
    expect(v.sampleSpread).toBeCloseTo(ref.spreadN1, DIGITS);
    expect(v.skewness).toBeCloseTo(ref.skewness!, DIGITS);
    expect(v.fences!.low).toBeCloseTo(ref.fences.low, DIGITS);
    expect(v.fences!.high).toBeCloseTo(ref.fences.high, DIGITS);
    expect(v.outlierCount).toBe(0);
    expect(v.message).toBeNull();
    expect(v.readout).toBe('9 points · 0 points outside the fences (ringed) · fences at 4.5 and 32.5');
  });

  test('"Add one far-away point" moves the mean and leaves the median where it was, and the new point is ringed', () => {
    const ref = fixture.withFarAway;
    const state = after({ type: 'addFarAway' });
    expect(state.values).toEqual(ref.values);
    expect(FAR_AWAY).toBe(ref.values[ref.values.length - 1]);
    const v = view(state);
    expect(v.mean).toBeCloseTo(ref.mean, DIGITS);
    expect(v.median).toBeCloseTo(ref.median, DIGITS);
    expect(v.iqr).toBeCloseTo(ref.iqr, DIGITS);
    expect(v.sampleSpread).toBeCloseTo(ref.spreadN1, DIGITS);
    expect(v.skewness).toBeCloseTo(ref.skewness!, DIGITS);
    expect(v.outlierCount).toBe(1);
    expect(v.points.filter((p) => p.ring).map((p) => p.x)).toEqual([FAR_AWAY]);
    expect(v.mean! - view(INITIAL).mean!).toBeGreaterThan(4);
    expect(v.median).toBe(view(INITIAL).median);
    expect(v.range).toBe(ref.range);
  });

  test('the far-away point dragged back to 35 is inside the fences and loses its ring (step 4 of "Try this")', () => {
    const v = view(after({ type: 'addFarAway' }, { type: 'movePoint', index: 9, x: 35 }));
    expect(v.fences!.high).toBe(37.75);
    expect(v.outlierCount).toBe(0);
    expect(v.points.some((p) => p.ring)).toBe(false);
  });

  test('points can be added and dragged; values are kept to one decimal and inside the axis', () => {
    const state = after({ type: 'addPoint', x: 33.333 }, { type: 'movePoint', index: 0, x: -20 }, { type: 'movePoint', index: 1, x: 999 });
    expect(state.values).toHaveLength(10);
    expect(state.values[9]).toBe(33.3);
    expect(state.values[0]).toBe(0);
    expect(state.values[1]).toBe(70);
  });

  test('a move or an add that is not a number changes nothing', () => {
    expect(after({ type: 'addPoint', x: Number.NaN })).toEqual(INITIAL);
    expect(after({ type: 'movePoint', index: 2, x: Number.NaN })).toEqual(INITIAL);
    expect(after({ type: 'movePoint', index: 99, x: 5 })).toEqual(INITIAL);
  });

  test(`keeps between ${MIN_POINTS} and ${MAX_POINTS} points`, () => {
    const many = Array.from({ length: 40 }, (): Action => ({ type: 'addPoint', x: 40 }));
    const full = after(...many);
    expect(full.values).toHaveLength(MAX_POINTS);
    expect(reduce(full, { type: 'addFarAway' }).values).toHaveLength(MAX_POINTS);
    expect(view(full).message?.text).toContain(`${MAX_POINTS} points`);
    const few = after(...Array.from({ length: 20 }, (): Action => ({ type: 'removeLast' })));
    expect(few.values).toEqual([12, 14]);
    expect(reduce(few, { type: 'removeLast' })).toBe(few);
    expect(reduce(few, { type: 'movePoint', index: 1, x: 50 }).values).toEqual([12, 50]);
  });

  test('no action changes the first state or the list of the lesson (both are shared)', () => {
    Object.freeze(INITIAL);
    Object.freeze(INITIAL.values);
    Object.freeze(TRAVEL_TIMES);
    const actions: Action[] = [
      { type: 'addPoint', x: 40 },
      { type: 'addFarAway' },
      { type: 'movePoint', index: 0, x: 3 },
      { type: 'removeLast' },
      { type: 'reset' },
    ];
    for (const action of actions) expect(() => view(reduce(INITIAL, action))).not.toThrow();
    expect(INITIAL.values).toEqual([12, 14, 15, 16, 18, 18, 22, 25, 31]);
  });

  test('equal values are stacked upwards, so every point stays visible even when more than 8 share one value (K6)', () => {
    const v = view(INITIAL);
    const eighteens = v.points.filter((p) => p.x === 18);
    expect(eighteens).toHaveLength(2);
    expect(eighteens[1].y).toBeGreaterThan(eighteens[0].y);
    expect(v.points.every((p) => p.y > 0 && p.y < 10)).toBe(true);

    const twentyEqual = view({ values: Array.from({ length: 20 }, () => 25) });
    const ys = twentyEqual.points.map((p) => p.y);
    expect(new Set(ys).size).toBe(20);
    expect(ys.every((y) => y >= 4.2 && y <= 9.5)).toBe(true);
  });

  test('reset brings back the first state', () => {
    expect(reduce(after({ type: 'addFarAway' }, { type: 'removeLast' }, { type: 'movePoint', index: 0, x: 3 }), { type: 'reset' })).toEqual(INITIAL);
  });
});

describe('data at the edge (Review Focus 3)', () => {
  const allAt = (x: number) => after(...INITIAL.values.map((_, index): Action => ({ type: 'movePoint', index, x })));

  test('all points at one value: spread 0, skewness not defined, no outlier, a message in words and nothing that is not a number', () => {
    const v = view(allAt(20));
    expect(v.sampleSpread).toBe(0);
    expect(v.range).toBe(0);
    expect(v.iqr).toBe(0);
    expect(v.skewness).toBeNull();
    expect(v.outlierCount).toBe(0);
    expect(v.message?.text).toContain('not defined');
    const numbers = [v.mean, v.median, v.range, v.iqr, v.sampleSpread, ...v.points.flatMap((p) => [p.x, p.y]), ...v.paths.flatMap((p) => p.points.flatMap((q) => [q.x, q.y]))];
    expect(numbers.every((n) => n === null || Number.isFinite(n))).toBe(true);
  });

  test('the IQR is 0 but one point is elsewhere: no point is flagged, and the message says why', () => {
    const state = after(...INITIAL.values.slice(0, 8).map((_, index): Action => ({ type: 'movePoint', index, x: 20 })));
    const v = view(state);
    expect(v.iqr).toBe(0);
    expect(v.skewness).not.toBeNull();
    expect(v.outlierCount).toBe(0);
    expect(v.points.some((p) => p.ring)).toBe(false);
    expect(v.message?.text).toBe(
      'The middle half of the points sit on one value, so the IQR is 0. The 1.5 × IQR rule would then call every point that is not on that value an outlier, so this graph flags none.',
    );
    // the readout does not say "0 points outside the fences" while the point at 31 lies beyond them
    expect(v.readout).toBe('9 points · fences at 20 and 20 (no point is flagged, because the IQR is 0)');
  });

  test('two points: every tile has a value, the skewness is 0', () => {
    const v = view(after(...Array.from({ length: 7 }, (): Action => ({ type: 'removeLast' }))));
    expect([v.mean, v.median, v.range, v.iqr, v.sampleSpread, v.skewness].every((n) => n !== null && Number.isFinite(n))).toBe(true);
    expect(v.skewness).toBeCloseTo(0, 12);
  });
});
