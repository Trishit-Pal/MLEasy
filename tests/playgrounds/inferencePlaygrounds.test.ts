import { describe, expect, test } from 'vitest';
import {
  INITIAL as MLE_INIT,
  reduce as reduceMle,
  view as viewMle,
} from '../../src/playgrounds/mleState';
import {
  INITIAL as CI_INIT,
  reduce as reduceCi,
  viewIntervals,
  viewProportion,
} from '../../src/playgrounds/ciState';

describe('inference playgrounds state and views', () => {
  test('MLE playground peaks at k/n in Bernoulli mode and matches Gaussian MLE', () => {
    const base = viewMle(MLE_INIT);
    expect(base.mleValue).toBe('p̂ = 0.700');
    expect(base.llGap).toBeGreaterThan(1.5);

    const atPeak = reduceMle(MLE_INIT, { type: 'setPGuess', p: 0.7 });
    expect(viewMle(atPeak).llGap).toBeCloseTo(0, 6);

    const changedN = reduceMle(MLE_INIT, { type: 'setN', n: 10 });
    expect(changedN.k).toBe(9);

    const gaussian = reduceMle(MLE_INIT, { type: 'setMode', mode: 'gaussian' });
    const gView = viewMle(gaussian);
    expect(gView.mleValue).toContain('19.0');
    expect(reduceMle(gaussian, { type: 'reset' })).toEqual(MLE_INIT);
  });

  test('Confidence intervals playground simulates coverage and preserves [0, 1] with Wilson', () => {
    const base = viewIntervals(CI_INIT);
    expect(base.sim.intervals).toHaveLength(30);
    expect(base.sim.coverage).toBeGreaterThan(0.7);
    expect(base.commuteCi.low).toBeCloseTo(14.3720, 3);
    expect(base.commuteCi.high).toBeCloseTo(23.6280, 3);

    const resampled = reduceCi(CI_INIT, { type: 'resample' });
    expect(resampled.seed).toBe(CI_INIT.seed + 1);

    const wide = reduceCi(CI_INIT, { type: 'setConfidence', confidence: 0.99 });
    expect(viewIntervals(wide).sim.meanWidth).toBeGreaterThan(base.sim.meanWidth);

    const prop = viewProportion(CI_INIT);
    expect(prop.waldOutOfBounds).toBe(true);
    expect(prop.res.wilson[0]).toBeGreaterThan(0);
    expect(prop.res.wilson[1]).toBeLessThan(1);
    expect(reduceCi(prop ? CI_INIT : CI_INIT, { type: 'reset' })).toEqual(CI_INIT);
  });
});
