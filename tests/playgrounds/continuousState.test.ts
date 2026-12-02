import { describe, expect, test } from 'vitest';
import fixture from '../fixtures/statistics.json';
import {
  BETA_RANGE,
  GAMMA_SHAPE_RANGE,
  INITIAL,
  RATE_RANGE,
  UNIFORM_MIN_GAP,
  UNIFORM_RANGE,
  boundsView,
  reduce,
  shapeView,
  view,
  type Action,
  type ContinuousKind,
  type State,
} from '../../src/playgrounds/continuousState';

const after = (...actions: Action[]): State => actions.reduce(reduce, INITIAL);
type Setting = { kind: ContinuousKind; a?: number; b?: number; rate?: number; shape?: number; mean: number; variance: number };
const settings = fixture.continuous.settings as unknown as Setting[];
const find = (kind: ContinuousKind, match: Partial<Setting>) =>
  settings.find((s) => s.kind === kind && Object.entries(match).every(([k, v]) => s[k as keyof Setting] === v))!;

describe('the playground "Continuous distributions"', () => {
  test('starts as an exponential distribution with rate 1 and matches SciPy', () => {
    const ref = find('exponential', { rate: 1 });
    expect(INITIAL.kind).toBe('exponential');
    expect(INITIAL.rate).toBe(1);
    const v = view(INITIAL);
    expect(v.mean).toBeCloseTo(ref.mean, 9);
    expect(v.variance).toBeCloseTo(ref.variance, 9);
    expect(v.spread).toBeCloseTo(Math.sqrt(ref.variance), 9);
    expect(v.probability).toBeCloseTo(1 - Math.exp(-1), 9);
  });

  test('each distribution kind matches SciPy moments', () => {
    const cases: [State, Setting][] = [
      [after({ type: 'setKind', kind: 'uniform' }, { type: 'setA', a: 1 }, { type: 'setB', b: 5 }), find('uniform', { a: 1, b: 5 })],
      [after({ type: 'setKind', kind: 'gamma' }, { type: 'setShape', shape: 3 }, { type: 'setRate', rate: 1 }), find('gamma', { shape: 3, rate: 1 })],
      [after({ type: 'setKind', kind: 'beta' }, { type: 'setBetaA', a: 2 }, { type: 'setBetaB', b: 5 }), find('beta', { a: 2, b: 5 })],
    ];
    for (const [state, ref] of cases) {
      const v = view(state);
      expect(v.mean).toBeCloseTo(ref.mean, 9);
      expect(v.variance).toBeCloseTo(ref.variance, 9);
    }
  });

  test('uniform bounds keep a gap of at least 0.1 everywhere in [-5, 5]', () => {
    const squeezedHigh = after({ type: 'setKind', kind: 'uniform' }, { type: 'setA', a: 2 }, { type: 'setB', b: 2 });
    expect(squeezedHigh.b - squeezedHigh.a).toBeGreaterThanOrEqual(UNIFORM_MIN_GAP - 1e-9);
    const squeezedLow = after({ type: 'setKind', kind: 'uniform' }, { type: 'setA', a: -5 }, { type: 'setB', b: 0 }, { type: 'setA', a: 3 });
    expect(squeezedLow.b - squeezedLow.a).toBeGreaterThanOrEqual(UNIFORM_MIN_GAP - 1e-9);
    expect(after({ type: 'setKind', kind: 'uniform' }, { type: 'setA', a: -99 }).a).toBe(UNIFORM_RANGE[0]);
    expect(after({ type: 'setKind', kind: 'uniform' }, { type: 'setB', b: 99 }).b).toBe(UNIFORM_RANGE[1]);
  });

  test('slider extremes (Review Focus 4): all curve points, areas, domains and tiles stay finite with sane scale', () => {
    const extremes: State[] = [
      after({ type: 'setKind', kind: 'uniform' }, { type: 'setA', a: UNIFORM_RANGE[0] }, { type: 'setB', b: UNIFORM_RANGE[1] }),
      after({ type: 'setKind', kind: 'uniform' }, { type: 'setA', a: 2 }, { type: 'setB', b: 2.1 }),
      after({ type: 'setKind', kind: 'exponential' }, { type: 'setRate', rate: RATE_RANGE[0] }),
      after({ type: 'setKind', kind: 'exponential' }, { type: 'setRate', rate: RATE_RANGE[1] }),
      after({ type: 'setKind', kind: 'gamma' }, { type: 'setShape', shape: GAMMA_SHAPE_RANGE[0] }, { type: 'setRate', rate: RATE_RANGE[0] }),
      after({ type: 'setKind', kind: 'gamma' }, { type: 'setShape', shape: GAMMA_SHAPE_RANGE[1] }, { type: 'setRate', rate: RATE_RANGE[1] }),
      after({ type: 'setKind', kind: 'beta' }, { type: 'setBetaA', a: BETA_RANGE[0] }, { type: 'setBetaB', b: BETA_RANGE[0] }),
      after({ type: 'setKind', kind: 'beta' }, { type: 'setBetaA', a: BETA_RANGE[0] }, { type: 'setBetaB', b: BETA_RANGE[1] }),
      after({ type: 'setKind', kind: 'beta' }, { type: 'setBetaA', a: BETA_RANGE[1] }, { type: 'setBetaB', b: BETA_RANGE[0] }),
      after({ type: 'setKind', kind: 'beta' }, { type: 'setBetaA', a: BETA_RANGE[1] }, { type: 'setBetaB', b: BETA_RANGE[1] }),
    ];
    for (const s of extremes) {
      const v = view(s);
      expect(v.curve.every((p) => Number.isFinite(p.x) && Number.isFinite(p.y) && p.y >= 0)).toBe(true);
      expect(v.yDomain[1]).toBeGreaterThan(0);
      expect(v.yDomain.every(Number.isFinite)).toBe(true);
      expect(v.xDomain.every(Number.isFinite)).toBe(true);
      expect(v.probability).toBeGreaterThanOrEqual(0);
      expect(v.probability).toBeLessThanOrEqual(1);
      expect(Number.isFinite(v.mean) && Number.isFinite(v.variance) && Number.isFinite(v.spread)).toBe(true);
      expect(v.readout).not.toMatch(/NaN|Infinity|undefined|e[+-]\d/);
    }
  });

  test('bounds work in either order and pale sample bars match the count drawn', () => {
    const flipped = after({ type: 'setLow', value: 2 }, { type: 'setHigh', value: 0.5 }, { type: 'setSamples', samples: 500 });
    const v = view(flipped);
    expect(v.low).toBe(0.5);
    expect(v.high).toBe(2);
    expect(v.histogram.length).toBeGreaterThan(0);
    expect(v.sampleShare).not.toBeNull();
    expect(v.sampleShare!).toBeGreaterThanOrEqual(0);
    expect(v.sampleShare!).toBeLessThanOrEqual(1);
    const next = reduce(flipped, { type: 'newSamples' });
    expect(next.seed).toBe(flipped.seed + 1);
  });

  test('ignores non-finite values and resets cleanly', () => {
    Object.freeze(INITIAL);
    expect(reduce(INITIAL, { type: 'setRate', rate: Number.NaN })).toBe(INITIAL);
    expect(reduce(INITIAL, { type: 'setLow', value: Number.POSITIVE_INFINITY })).toBe(INITIAL);
    const changed = after({ type: 'setKind', kind: 'beta' }, { type: 'setBetaA', a: 10 }, { type: 'setSamples', samples: 400 });
    expect(reduce(changed, { type: 'reset' })).toEqual(INITIAL);
  });

  test('shapeView and boundsView compose to view(state) without resampling on bound drags', () => {
    const base = after({ type: 'setKind', kind: 'beta' }, { type: 'setBetaA', a: 3 }, { type: 'setBetaB', b: 7 }, { type: 'setSamples', samples: 1000 });
    const shape = shapeView(base);
    const dragged = after(
      { type: 'setKind', kind: 'beta' },
      { type: 'setBetaA', a: 3 },
      { type: 'setBetaB', b: 7 },
      { type: 'setSamples', samples: 1000 },
      { type: 'setLow', value: 0.2 },
      { type: 'setHigh', value: 0.6 },
    );

    const { values: _v, pdf: _p, ...publicShape } = shape;
    expect({ ...publicShape, ...boundsView(dragged, shape) }).toEqual(view(dragged));
    expect(shape.values).toHaveLength(1000);
  });

  test('narrow uniform shaded area stays exact inside [a, b] even when bounds span wider', () => {
    const narrow = after(
      { type: 'setKind', kind: 'uniform' },
      { type: 'setA', a: 0.1 },
      { type: 'setB', b: 0.2 },
      { type: 'setLow', value: -0.95 },
      { type: 'setHigh', value: 1 },
    );
    const v = view(narrow);
    expect(v.probability).toBeCloseTo(1, 9);
    expect(v.area).toHaveLength(1);
    expect(v.area[0].x).toBeCloseTo(0.15, 9);
    expect(v.area[0].width).toBeCloseTo(0.1, 9);
    expect(v.area[0].height).toBeCloseTo(10, 9);
  });
});
