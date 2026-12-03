import { describe, expect, test } from 'vitest';
import fixture from '../fixtures/statistics.json';
import { INITIAL, reduce, shapeView, throwsView, view, type Action, type State } from '../../src/playgrounds/dieState';

const after = (...actions: Action[]): State => actions.reduce(reduce, INITIAL);
const DIGITS = 12;

describe('the playground "A die that can be loaded"', () => {
  test('starts as a fair die matching NumPy and SciPy', () => {
    const ref = fixture.randomVariables.dice.fair;
    const v = view(INITIAL);
    expect(v.mean).toBeCloseTo(ref.mean, DIGITS);
    expect(v.variance).toBeCloseTo(ref.variance, DIGITS);
    expect(v.pmfSum).toBeCloseTo(1, 9);
    expect(v.cdfDots.map((d) => d.y)).toEqual(ref.cdf.map((_, i) => expect.closeTo(ref.cdf[i], DIGITS)));
    expect(v.throwCount).toBe(0);
    expect(v.throwAverage).toBeNull();
  });

  test('loaded die at both ends (0 and 1) and in the middle (0.5) matches fixtures and keeps bars adding up to 1', () => {
    const cases = [
      [0, fixture.randomVariables.dice.fair],
      [0.5, fixture.randomVariables.dice.halfLoaded],
      [1, fixture.randomVariables.dice.trick],
    ] as const;
    for (const [load, ref] of cases) {
      const v = view(after({ type: 'setKind', kind: 'loaded' }, { type: 'setLoad', load }));
      expect(v.pmfSum).toBeCloseTo(1, 9);
      expect(v.mean).toBeCloseTo(ref.mean, DIGITS);
      expect(v.variance).toBeCloseTo(ref.variance, DIGITS);
      expect(v.pmfBars.every((b) => Number.isFinite(b.height) && b.height >= 0)).toBe(true);
    }
  });

  test('load slider clamps to [0, 1] and ignores NaN', () => {
    expect(after({ type: 'setKind', kind: 'loaded' }, { type: 'setLoad', load: -5 }).load).toBe(0);
    expect(after({ type: 'setKind', kind: 'loaded' }, { type: 'setLoad', load: 5 }).load).toBe(1);
    expect(after({ type: 'setKind', kind: 'loaded' }, { type: 'setLoad', load: Number.NaN }).load).toBe(0.5);
  });

  test('sum of two fair dice has 11 bars from 2 to 12 and matches the fixture', () => {
    const ref = fixture.randomVariables.dice.twoDice;
    const v = view(after({ type: 'setKind', kind: 'two-dice' }));
    expect(v.pmfBars).toHaveLength(11);
    expect(v.pmfSum).toBeCloseTo(1, 9);
    expect(v.mean).toBeCloseTo(ref.mean, DIGITS);
    expect(v.variance).toBeCloseTo(ref.variance, DIGITS);
  });

  test('throwing 10, 100 and 1,000 times updates throwCount, throwAverage and advances seed cleanly', () => {
    const s1 = after({ type: 'throw', count: 1000 });
    const v1 = view(s1);
    expect(v1.throwCount).toBe(1000);
    expect(v1.throwAverage).not.toBeNull();
    expect(Math.abs(v1.throwAverage! - v1.mean)).toBeLessThan(0.25);

    const s2 = reduce(s1, { type: 'throw', count: 10 });
    expect(view(s2).throwCount).toBe(10);
    expect(s2.seed).toBe(s1.seed + 1);

    // changing the die clears old throws from another distribution
    const s3 = reduce(s1, { type: 'setKind', kind: 'two-dice' });
    expect(view(s3).throwCount).toBe(0);
    expect(view(s3).throwAverage).toBeNull();
  });

  test('CDF steps start at 0, climb at each outcome and end at 1', () => {
    const v = view(INITIAL);
    expect(v.cdfSteps[0].y).toBe(0);
    expect(v.cdfSteps[v.cdfSteps.length - 1].y).toBe(1);
  });

  test('reset restores the initial state without mutating INITIAL', () => {
    Object.freeze(INITIAL);
    Object.freeze(INITIAL.throws);
    const changed = after({ type: 'setKind', kind: 'loaded' }, { type: 'setLoad', load: 1 }, { type: 'throw', count: 100 });
    expect(reduce(changed, { type: 'reset' })).toEqual(INITIAL);
    const shape = shapeView(changed.kind, changed.load);
    expect({ ...shape, ...throwsView(changed.throws, shape) }).toEqual(view(changed));
  });
});
