import { describe, expect, test } from 'vitest';
import { HOURS, INITIAL, reduce, view, type Action, type State } from '../../src/playgrounds/sCurveState';
import fixture from '../fixtures/classification.json';

const curveAfter = (...actions: Action[]): State => actions.reduce(reduce, INITIAL);

describe('part 1: an S-curve shaped by hand (hours studied, pass or fail)', () => {
  test('starts with a poor curve; 24 students are drawn at height 0 (failed) or 1 (passed)', () => {
    const v = view(INITIAL);
    expect(HOURS).toHaveLength(24);
    expect(v.points).toHaveLength(24);
    expect(v.points.every((p) => p.y === 0 || p.y === 1)).toBe(true);
    expect(v.loss).toBeGreaterThan(v.bestLoss + 0.1);
  });

  test('the curve is the sigmoid of steepness × (hours − middle): one half at the middle, rising to the right', () => {
    const v = view(curveAfter({ type: 'setSteepness', steepness: 2 }, { type: 'setMiddle', middle: 4 }));
    const at = (x: number) => v.curve.reduce((best, p) => (Math.abs(p.x - x) < Math.abs(best.x - x) ? p : best)).y;
    expect(at(4)).toBeCloseTo(0.5, 6);
    expect(at(5)).toBeCloseTo(1 / (1 + Math.exp(-2)), 6);
    for (let i = 1; i < v.curve.length; i++) expect(v.curve[i].y).toBeGreaterThanOrEqual(v.curve[i - 1].y);
    expect(v.curve.every((p) => p.y >= 0 && p.y <= 1)).toBe(true);
  });

  test('"use the best values" jumps to the model scikit-learn finds, and no other setting has a smaller loss', () => {
    const best = curveAfter({ type: 'useBest' });
    const { w, b } = fixture.logistic.passFail;
    expect(best.steepness).toBeCloseTo(w, 2);
    expect(best.middle).toBeCloseTo(-b / w, 2);
    const v = view(best);
    expect(v.loss).toBeCloseTo(v.bestLoss, 9);
    for (const [steepness, middle] of [[2, 4.4], [3, 4.5], [2.5, 4], [1, 5]]) {
      expect(view(curveAfter({ type: 'setSteepness', steepness }, { type: 'setMiddle', middle })).loss).toBeGreaterThan(v.bestLoss);
    }
  });

  test('the threshold line stands where the curve crosses the threshold', () => {
    const state = curveAfter({ type: 'setSteepness', steepness: 2 }, { type: 'setMiddle', middle: 4 });
    expect(view(state).cutX).toBeCloseTo(4, 9);
    const strict = view(reduce(state, { type: 'setThreshold', threshold: 0.8 }));
    expect(strict.cutX!).toBeCloseTo(4 + Math.log(4) / 2, 9);
    expect(strict.cutX!).toBeGreaterThan(4);
  });

  test('students right of the line are called "pass"; the four counts add up to all 24 students', () => {
    const v = view(curveAfter({ type: 'useBest' }));
    const { rightPass, wrongPass, rightFail, wrongFail } = v.counts;
    expect(rightPass + wrongPass + rightFail + wrongFail).toBe(24);
    expect(rightPass + wrongPass).toBe(HOURS.filter((p) => p.x > v.cutX!).length);
    expect(v.accuracy).toBeCloseTo((rightPass + rightFail) / 24, 12);
    expect(v.accuracy).toBeGreaterThan(0.9);
  });

  test('a stricter threshold never calls more students "pass"', () => {
    const called = (threshold: number) => {
      const { rightPass, wrongPass } = view(curveAfter({ type: 'useBest' }, { type: 'setThreshold', threshold })).counts;
      return rightPass + wrongPass;
    };
    expect(called(0.9)).toBeLessThanOrEqual(called(0.5));
    expect(called(0.5)).toBeLessThanOrEqual(called(0.1));
  });

  test('the settings stay inside their ranges, and the line is not drawn when it falls outside the graph', () => {
    expect(curveAfter({ type: 'setSteepness', steepness: 0 }).steepness).toBe(0.1);
    expect(curveAfter({ type: 'setSteepness', steepness: 99 }).steepness).toBe(5);
    expect(curveAfter({ type: 'setMiddle', middle: -4 }).middle).toBe(0);
    expect(curveAfter({ type: 'setThreshold', threshold: 1 }).threshold).toBe(0.95);
    expect(curveAfter({ type: 'setThreshold', threshold: 0 }).threshold).toBe(0.05);
    const outside = view(curveAfter({ type: 'setSteepness', steepness: 0.1 }, { type: 'setMiddle', middle: 0 }, { type: 'setThreshold', threshold: 0.95 }));
    expect(outside.cutX).toBeNull(); // the curve never gets up to 0.95 on this graph
    expect(outside.counts.rightPass + outside.counts.wrongPass).toBe(0);
    expect(Number.isFinite(outside.loss)).toBe(true);
  });
});
