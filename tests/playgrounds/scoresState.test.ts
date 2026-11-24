import { describe, expect, test } from 'vitest';
import { INITIAL, SCORE_RANGE, reduce, view, type Action, type State } from '../../src/playgrounds/scoresState';

const sum = (values: number[]) => values.reduce((total, v) => total + v, 0);

const scoresAfter = (...actions: Action[]): State => actions.reduce(reduce, INITIAL);

describe('part 1: from scores to chances', () => {
  test('starts with the scores 2, 1 and 0 of the worked example: chances 66.5%, 24.5% and 9.0%', () => {
    const v = view(INITIAL);
    expect(INITIAL.scores).toEqual([2, 1, 0]);
    expect(v.chances.map((c) => Number(c.toFixed(3)))).toEqual([0.665, 0.245, 0.09]);
    expect(v.winner).toBe(0);
    expect(v.bars.map((bar) => bar.height)).toEqual(v.chances);
  });

  test('the chances always add up to 1, whatever the sliders say', () => {
    for (const scores of [[5, 5, 5], [-5, 0, 5], [5, -5, -5], [0.3, -1.2, 4.4]]) {
      const state = scores.reduce((s, value, index) => reduce(s, { type: 'setScore', index, value }), INITIAL);
      expect(sum(view(state).chances)).toBeCloseTo(1, 12);
    }
  });

  test('raising one score raises its own chance and lowers the others', () => {
    const before = view(INITIAL).chances;
    const afterRaise = view(scoresAfter({ type: 'setScore', index: 2, value: 3 })).chances;
    expect(afterRaise[2]).toBeGreaterThan(before[2]);
    expect(afterRaise[0]).toBeLessThan(before[0]);
    expect(afterRaise[1]).toBeLessThan(before[1]);
    expect(view(scoresAfter({ type: 'setScore', index: 2, value: 3 })).winner).toBe(2);
  });

  test('a score stays inside the slider range, and a wrong index changes nothing', () => {
    expect(scoresAfter({ type: 'setScore', index: 0, value: 99 }).scores[0]).toBe(SCORE_RANGE[1]);
    expect(scoresAfter({ type: 'setScore', index: 0, value: -99 }).scores[0]).toBe(SCORE_RANGE[0]);
    expect(scoresAfter({ type: 'setScore', index: 7, value: 1 })).toBe(INITIAL);
    expect(scoresAfter({ type: 'setScore', index: 1, value: NaN })).toBe(INITIAL);
    expect(reduce(scoresAfter({ type: 'setScore', index: 0, value: 4 }), { type: 'reset' })).toEqual(INITIAL);
  });
});
