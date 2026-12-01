import { describe, expect, test } from 'vitest';
import fixture from '../fixtures/statistics.json';
import {
  GEOMETRIC_P_RANGE,
  INITIAL,
  N_RANGE,
  P_RANGE,
  RATE_RANGE,
  reduce,
  view,
  type Action,
  type Kind,
  type State,
} from '../../src/playgrounds/discreteState';

const after = (...actions: Action[]): State => actions.reduce(reduce, INITIAL);
const KINDS: Kind[] = ['bernoulli', 'binomial', 'geometric', 'poisson'];
const sum = (values: number[]) => values.reduce((total, v) => total + v, 0);

type Setting = { kind: string; n?: number; p?: number; rate?: number; ks: number[]; pmf: number[]; cdf: number[]; mean: number; variance: number };
const settings = fixture.discrete.settings as unknown as Setting[];
const find = (kind: string, key: 'n' | 'p' | 'rate', value: number, other?: number) =>
  settings.find((s) => s.kind === kind && s[key] === value && (other === undefined || s.p === other))!;

describe('the playground "Discrete distributions"', () => {
  test('starts as a binomial with 10 tries and chance 0.3 and matches SciPy', () => {
    const ref = find('binomial', 'n', 10);
    expect(INITIAL.kind).toBe('binomial');
    expect(INITIAL.n).toBe(10);
    expect(INITIAL.p).toBe(0.3);
    const v = view(INITIAL);
    expect(v.mean).toBeCloseTo(ref.mean, 12);
    expect(v.variance).toBeCloseTo(ref.variance, 12);
    expect(v.spread).toBeCloseTo(Math.sqrt(ref.variance), 12);
    expect(v.atMost).toBeCloseTo(ref.cdf[ref.ks.indexOf(INITIAL.k)], 9);
    expect(v.here).toBeCloseTo(ref.pmf[ref.ks.indexOf(INITIAL.k)], 9);
    v.bars.forEach((bar) => expect(bar.height).toBeCloseTo(ref.pmf[ref.ks.indexOf(Math.round(bar.x))], 9));
  });

  test('each kind of distribution matches SciPy with its own sliders', () => {
    const cases: [State, Setting][] = [
      [after({ type: 'setKind', kind: 'bernoulli' }), find('bernoulli', 'p', 0.3)],
      [after({ type: 'setKind', kind: 'geometric' }), find('geometric', 'p', 0.3)],
      [after({ type: 'setKind', kind: 'poisson' }, { type: 'setRate', rate: 10 }), find('poisson', 'rate', 10)],
    ];
    for (const [state, ref] of cases) {
      const v = view(state);
      expect(v.mean).toBeCloseTo(ref.mean, 12);
      expect(v.variance).toBeCloseTo(ref.variance, 12);
      expect(v.atMost).toBeCloseTo(ref.cdf[ref.ks.indexOf(state.k)], 9);
    }
  });

  test('the slider ends: p = 0 and 1, n = 1 and 100, the largest rate, every k: all finite, the bars plus the cut-off share add up to 1', () => {
    const states: State[] = [];
    for (const p of P_RANGE) for (const kind of ['bernoulli', 'binomial'] as const) for (const n of N_RANGE) states.push(after({ type: 'setKind', kind }, { type: 'setN', n }, { type: 'setP', p }));
    for (const p of GEOMETRIC_P_RANGE) states.push(after({ type: 'setKind', kind: 'geometric' }, { type: 'setP', p }));
    for (const rate of RATE_RANGE) states.push(after({ type: 'setKind', kind: 'poisson' }, { type: 'setRate', rate }));
    for (const state of states) {
      const v = view(state);
      const label = JSON.stringify(state);
      expect(v.bars.length, label).toBeGreaterThan(0);
      expect(v.bars.every((b) => Number.isFinite(b.x) && Number.isFinite(b.height) && b.height >= 0 && b.height <= 1), label).toBe(true);
      expect(Math.abs(sum(v.bars.map((b) => b.height)) + v.cutOff - 1), label).toBeLessThan(1e-9);
      expect(v.xDomain.every(Number.isFinite) && v.yDomain.every(Number.isFinite) && v.yDomain[1] > 0, label).toBe(true);
      for (const x of [v.mean, v.variance, v.spread, v.atMost, v.here]) expect(Number.isFinite(x), label).toBe(true);
      expect(v.atMost).toBeGreaterThan(0 - 1e-12);
      expect(v.atMost).toBeLessThanOrEqual(1);
      expect(v.kRange[0]).toBeLessThanOrEqual(state.k);
      expect(state.k).toBeLessThanOrEqual(v.kRange[1]);
      expect(v.readout, label).not.toMatch(/NaN|Infinity|undefined|e[+-]\d/);
    }
  });

  test('k at every position of a distribution gives a chance from 0 to 1 that never falls', () => {
    for (const kind of KINDS) {
      const base = after({ type: 'setKind', kind });
      const [first, last] = view(base).kRange;
      let before = 0;
      for (let k = first; k <= last; k++) {
        const v = view(reduce(base, { type: 'setK', k }));
        expect(v.atMost).toBeGreaterThanOrEqual(before);
        expect(v.atMost).toBeLessThanOrEqual(1);
        before = v.atMost;
      }
      expect(before).toBeGreaterThan(1 - 1e-6);
    }
  });

  test('the geometric chance cannot go below 0.01 and its first value is 1', () => {
    const state = after({ type: 'setKind', kind: 'bernoulli' }, { type: 'setP', p: 0 }, { type: 'setKind', kind: 'geometric' });
    expect(state.p).toBe(0.01);
    expect(view(state).kRange[0]).toBe(1);
    expect(after({ type: 'setKind', kind: 'geometric' }, { type: 'setP', p: 0 }).p).toBe(0.01);
  });

  test('p is kept when the kind changes and the value fits', () => {
    expect(after({ type: 'setKind', kind: 'binomial' }, { type: 'setP', p: 0.6 }, { type: 'setKind', kind: 'geometric' }).p).toBe(0.6);
  });

  test('k is held inside the bars: a k beyond the last bar is brought back', () => {
    const wide = after({ type: 'setN', n: 100 }, { type: 'setP', p: 0.03 }, { type: 'setK', k: 100 });
    const last = view(wide).kRange[1];
    expect(last).toBeLessThan(100);
    expect(wide.k).toBe(last);
    const narrow = after({ type: 'setN', n: 100 }, { type: 'setP', p: 0.5 }, { type: 'setK', k: 60 }, { type: 'setN', n: 5 });
    expect(narrow.k).toBe(5);
    expect(after({ type: 'setK', k: -4 }).k).toBe(0);
    expect(after({ type: 'setKind', kind: 'geometric' }, { type: 'setK', k: 0 }).k).toBe(1);
    expect(after({ type: 'setKind', kind: 'geometric' }, { type: 'setK', k: 2.6 }).k).toBe(3);
  });

  test('moving to a distribution with fewer or other bars keeps k valid', () => {
    const state = after({ type: 'setKind', kind: 'geometric' }, { type: 'setP', p: 0.01 }, { type: 'setK', k: 900 }, { type: 'setKind', kind: 'bernoulli' });
    expect(state.k).toBe(1);
    const poisson = after({ type: 'setKind', kind: 'poisson' }, { type: 'setRate', rate: 30 }, { type: 'setK', k: 60 }, { type: 'setRate', rate: 0.1 });
    expect(poisson.k).toBe(view(poisson).kRange[1]);
  });

  test('sliders clamp, round to their step and ignore numbers that are not numbers', () => {
    expect(after({ type: 'setN', n: 0 }).n).toBe(1);
    expect(after({ type: 'setN', n: 1000 }).n).toBe(100);
    expect(after({ type: 'setN', n: 12.6 }).n).toBe(13);
    expect(after({ type: 'setN', n: Number.NaN })).toEqual(INITIAL);
    expect(after({ type: 'setP', p: -3 }).p).toBe(0);
    expect(after({ type: 'setP', p: 3 }).p).toBe(1);
    expect(after({ type: 'setP', p: 0.333 }).p).toBe(0.33);
    expect(after({ type: 'setP', p: Number.NaN })).toEqual(INITIAL);
    const poisson = after({ type: 'setKind', kind: 'poisson' });
    expect(reduce(poisson, { type: 'setRate', rate: 0 }).rate).toBe(0.1);
    expect(reduce(poisson, { type: 'setRate', rate: 99 }).rate).toBe(30);
    expect(reduce(poisson, { type: 'setRate', rate: 2.26 }).rate).toBe(2.3);
    expect(reduce(poisson, { type: 'setRate', rate: Number.POSITIVE_INFINITY })).toEqual(poisson);
    expect(reduce(poisson, { type: 'setK', k: Number.NaN })).toEqual(poisson);
  });

  test('a slider that the distribution does not have changes nothing', () => {
    expect(after({ type: 'setKind', kind: 'poisson' }, { type: 'setP', p: 0.9 }).p).toBe(0.3);
    expect(after({ type: 'setKind', kind: 'geometric' }, { type: 'setN', n: 50 }).n).toBe(10);
    expect(after({ type: 'setRate', rate: 20 }).rate).toBe(3);
  });

  test('the Poisson with the same mean is drawn on the binomial only, with the same bars and the gap to them', () => {
    const state = after({ type: 'setN', n: 100 }, { type: 'setP', p: 0.03 }, { type: 'setCompare', compare: true });
    const v = view(state);
    const poisson = find('poisson', 'rate', 3);
    expect(v.compare).not.toBeNull();
    expect(v.compare!.rate).toBeCloseTo(3, 12);
    expect(v.compare!.points).toHaveLength(v.bars.length);
    v.compare!.points.forEach((point) => expect(point.y).toBeCloseTo(poisson.pmf[poisson.ks.indexOf(Math.round(point.x))], 9));
    const gaps = v.bars.map((bar, i) => Math.abs(bar.height - v.compare!.points[i].y));
    expect(v.compare!.biggestGap).toBeCloseTo(Math.max(...gaps), 12);
    expect(v.compare!.biggestGap).toBeLessThan(0.01);
    // a coarser binomial is further from the Poisson: n = 10, p = 0.3
    expect(view(after({ type: 'setCompare', compare: true })).compare!.biggestGap).toBeGreaterThan(v.compare!.biggestGap);
    for (const kind of ['bernoulli', 'geometric', 'poisson'] as const) expect(view(reduce(state, { type: 'setKind', kind })).compare).toBeNull();
    expect(view(INITIAL).compare).toBeNull();
  });

  test('the Poisson drawn beside a binomial with p = 0 or p = 1 stays finite', () => {
    for (const p of P_RANGE) {
      const v = view(after({ type: 'setN', n: 100 }, { type: 'setP', p }, { type: 'setCompare', compare: true }));
      expect(v.compare!.points.every((point) => Number.isFinite(point.y) && point.y >= 0 && point.y <= 1)).toBe(true);
      expect(Number.isFinite(v.compare!.biggestGap)).toBe(true);
    }
  });

  test('marks for the mean and one spread each side lie on the right values', () => {
    const v = view(INITIAL);
    expect(v.marks.map((mark) => mark.points[0].x)).toEqual([expect.closeTo(3, 12), expect.closeTo(3 - Math.sqrt(2.1), 12), expect.closeTo(3 + Math.sqrt(2.1), 12)]);
    for (const mark of v.marks) {
      expect(mark.points).toHaveLength(2);
      expect(mark.points[0].x).toBe(mark.points[1].x);
      expect(mark.points[1].y).toBeCloseTo(v.yDomain[1], 12);
    }
  });

  test('the bars up to k are shaded and the others are faint', () => {
    const v = view(INITIAL);
    expect(v.bars.filter((bar) => !bar.faint).map((bar) => bar.x)).toEqual([0, 1, 2, 3]);
    expect(v.bars.filter((bar) => bar.faint).every((bar) => bar.x > INITIAL.k)).toBe(true);
  });

  test('the readout says how much chance the bars hold and names the share that is cut off', () => {
    expect(view(INITIAL).readout).toContain('chance in the bars adds up to 1');
    expect(view(INITIAL).readout).toContain('11 bars');
    const poisson = view(after({ type: 'setKind', kind: 'poisson' })).readout;
    expect(poisson).toContain('below 0.000001');
    expect(view(after({ type: 'setKind', kind: 'bernoulli' })).readout).not.toContain('below 0.000001');
    expect(view(after({ type: 'setP', p: 0 })).readout).toContain('1 bar');
  });

  test('changing the kind or a slider keeps the other numbers', () => {
    const state = after({ type: 'setN', n: 40 }, { type: 'setKind', kind: 'poisson' }, { type: 'setRate', rate: 12 }, { type: 'setKind', kind: 'binomial' });
    expect(state.n).toBe(40);
    expect(state.rate).toBe(12);
  });

  test('the same action again gives the same state object', () => {
    expect(reduce(INITIAL, { type: 'setKind', kind: 'binomial' })).toBe(INITIAL);
    expect(reduce(INITIAL, { type: 'setN', n: 10 })).toBe(INITIAL);
    expect(reduce(INITIAL, { type: 'setCompare', compare: false })).toBe(INITIAL);
  });

  test('reset restores the initial state without changing INITIAL', () => {
    Object.freeze(INITIAL);
    const changed = after({ type: 'setKind', kind: 'poisson' }, { type: 'setRate', rate: 20 }, { type: 'setK', k: 9 });
    expect(reduce(changed, { type: 'reset' })).toEqual(INITIAL);
  });
});
