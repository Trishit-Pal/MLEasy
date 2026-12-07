import { describe, expect, test } from 'vitest';
import { INITIAL, reduce, viewKl, viewMi } from '../../src/playgrounds/infoTheoryState';

describe('the information theory playground state', () => {
  test('KL mode switches presets, keeps KL asymmetric, and yields finite metrics', () => {
    const start = viewKl(INITIAL);
    expect(start.klPQ).toBeCloseTo(0.257262351, 5);
    expect(start.klQP).toBeCloseTo(0.264723422, 5);

    const uni = viewKl(reduce(INITIAL, { type: 'setPreset', preset: 'uniform' }));
    expect(uni.entropyP).toBeCloseTo(2.0, 10);
    expect(uni.klPQ).toBeCloseTo(0, 10);

    const zeroBin = reduce(INITIAL, { type: 'setPWeight', index: 3, value: 0 });
    const zeroView = viewKl(zeroBin);
    expect(Number.isNaN(zeroView.klQP)).toBe(true);
    expect(Number.isFinite(zeroView.klPQ)).toBe(true);
  });

  test('MI mode captures nonlinear U-curve despite near-zero Pearson r', () => {
    const miState = reduce(INITIAL, { type: 'setMode', mode: 'mi' });
    const shown = viewMi(miState);
    expect(Math.abs(shown.r)).toBeLessThan(0.15);
    expect(shown.mi).toBeGreaterThan(0.8);

    const ind = viewMi(reduce(miState, { type: 'setMiKind', kind: 'independent' }));
    expect(ind.mi).toBeLessThan(shown.mi);
  });
});
