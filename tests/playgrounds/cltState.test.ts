import { describe, expect, test } from 'vitest';
import {
  INITIAL,
  MAX_AVERAGES,
  SAMPLE_SIZE_RANGE,
  baseView,
  drawsView,
  reduce,
  view,
  type Action,
  type State,
} from '../../src/playgrounds/cltState';

const after = (...actions: Action[]): State => actions.reduce(reduce, INITIAL);

describe('the playground "Central Limit Theorem"', () => {
  test('starts with skewed population, sample size 25, and 200 initial averages', () => {
    expect(INITIAL.population).toBe('skewed');
    expect(INITIAL.sampleSize).toBe(25);
    const v = view(INITIAL);
    expect(v.count).toBe(200);
    expect(v.trueMean).toBe(1);
    expect(v.trueSe).toBeCloseTo(0.2, 12);
    expect(v.meanOfMeans).not.toBeNull();
    expect(v.spreadOfMeans).not.toBeNull();
    expect(v.atCap).toBe(false);
  });

  test('pressing Draw 1,000 eight times caps at 5,000 averages with a clear notice (Review Focus 5)', () => {
    let state = reduce(INITIAL, { type: 'clear' });
    expect(view(state).count).toBe(0);
    expect(view(state).meanOfMeans).toBeNull();
    for (let i = 0; i < 8; i++) state = reduce(state, { type: 'draw', howMany: 1000 });
    expect(state.means).toHaveLength(MAX_AVERAGES);
    const v = view(state);
    expect(v.count).toBe(5000);
    expect(v.atCap).toBe(true);
    expect(v.notice).toContain('5,000');
    expect(v.notice).toContain('cap');
    // Drawing one more at the cap keeps the exact same state
    expect(reduce(state, { type: 'draw', howMany: 1 })).toBe(state);
  });

  test('sample size 1 and 100 keep all curves, bars and tiles finite for every population (Review Focus 5)', () => {
    for (const population of ['skewed', 'two-bumps', 'die', 'rare-yes'] as const) {
      for (const sampleSize of SAMPLE_SIZE_RANGE) {
        const state = after({ type: 'setPopulation', population }, { type: 'setSampleSize', sampleSize }, { type: 'draw', howMany: 100 });
        const v = view(state);
        expect(v.populationCurve.every((p) => Number.isFinite(p.x) && Number.isFinite(p.y))).toBe(true);
        expect(v.populationBars.every((b) => Number.isFinite(b.x) && Number.isFinite(b.height))).toBe(true);
        expect(v.bellCurve.every((p) => Number.isFinite(p.x) && Number.isFinite(p.y))).toBe(true);
        expect(v.sampleBars.every((b) => Number.isFinite(b.x) && Number.isFinite(b.height))).toBe(true);
        expect(Number.isFinite(v.trueMean) && Number.isFinite(v.trueSe)).toBe(true);
        expect(Number.isFinite(v.meanOfMeans!) && Number.isFinite(v.spreadOfMeans!)).toBe(true);
        expect(v.readout).not.toMatch(/NaN|Infinity|undefined|e[+-]\d/);
      }
    }
  });

  test('rare-yes with sample size 1 explains why only two bars appear instead of a bell (Review Focus 5)', () => {
    const state = after({ type: 'setPopulation', population: 'rare-yes' }, { type: 'setSampleSize', sampleSize: 1 });
    const v = view(state);
    expect(v.notice).toContain('0 or 1');
    expect(v.sampleBars.length).toBeLessThanOrEqual(2);
  });

  test('changing population or sample size clears old averages and keeps parameters valid', () => {
    const changed = after({ type: 'setSampleSize', sampleSize: 500 });
    expect(changed.sampleSize).toBe(100);
    expect(changed.means).toEqual([]);
    const tooSmall = after({ type: 'setSampleSize', sampleSize: 0 });
    expect(tooSmall.sampleSize).toBe(1);
    expect(reduce(INITIAL, { type: 'setSampleSize', sampleSize: Number.NaN })).toBe(INITIAL);
    Object.freeze(INITIAL);
    expect(reduce(changed, { type: 'reset' })).toEqual(INITIAL);
  });

  test('baseView and drawsView split matches view(state) across draws without changing population curves', () => {
    const base = baseView(INITIAL.population, INITIAL.sampleSize);
    const drawn = reduce(INITIAL, { type: 'draw', howMany: 100 });
    const { bellPeak: _bp, binWidth: _bw, ...publicBase } = base;
    expect({ ...publicBase, ...drawsView(drawn, base) }).toEqual(view(drawn));
  });
});
