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
import {
  INITIAL as HT_INIT,
  reduce as reduceHt,
  viewMultiple,
  viewSingle,
} from '../../src/playgrounds/hypothesisState';
import {
  INITIAL as CT_INIT,
  reduce as reduceCt,
  viewCategorical,
  viewContinuous,
} from '../../src/playgrounds/choosingTestState';
import {
  INITIAL as RT_INIT,
  reduce as reduceRt,
  view as viewRt,
} from '../../src/playgrounds/regressionTableState';
import {
  INITIAL as RS_INIT,
  reduce as reduceRs,
  viewBootstrap,
  viewPermutation,
} from '../../src/playgrounds/resamplingState';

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

  test('Hypothesis tests playground computes single-test power and BH FDR', () => {
    const s = viewSingle(HT_INIT);
    expect(s.res.z).toBeCloseTo(2.0, 6);
    expect(s.res.pValue).toBeCloseTo(0.0455, 3);
    expect(s.res.power).toBeCloseTo(0.5160, 3);

    const larger = reduceHt(HT_INIT, { type: 'setN', n: 80 });
    expect(viewSingle(larger).res.power).toBeGreaterThan(0.94);

    const mult = viewMultiple(HT_INIT);
    expect(mult.sim.rows).toHaveLength(40);
    expect(mult.sim.counts.bonfFalsePositives).toBeLessThanOrEqual(mult.sim.counts.rawFalsePositives);
    expect(reduceHt(larger, { type: 'reset' })).toEqual(HT_INIT);
  });

  test('Choosing a test playground contrasts Welch t with Mann-Whitney under outliers and chi-square', () => {
    const clean = viewContinuous(CT_INIT);
    expect(clean.welch.pValue).toBeCloseTo(0.0015, 3);
    expect(clean.mw.pValue).toBeCloseTo(0.0049, 3);

    const spike = reduceCt(CT_INIT, { type: 'setOutlierBoost', boost: 35 });
    const spiked = viewContinuous(spike);
    expect(spiked.welch.pValue).toBeGreaterThan(0.8);
    expect(spiked.mw.pValue).toBeLessThan(0.1);
    expect(spiked.disagrees).toBe(false);

    const chi = viewCategorical(CT_INIT);
    expect(chi.chi.chi2).toBeCloseTo(7.2727, 3);
    expect(chi.chi.pValue).toBeCloseTo(0.0070, 3);
    expect(reduceCt(spike, { type: 'reset' })).toEqual(CT_INIT);
  });

  test('Regression table playground matches statsmodels OLS and widens prediction band past mean CI', () => {
    const clean = viewRt(RT_INIT);
    expect(clean.fit.fStat).toBeCloseTo(clean.fit.tSlope ** 2, 8);
    expect(clean.fit.rSquared).toBeGreaterThan(0.98);
    const mid = clean.bands[24];
    expect(mid.piHigh - mid.piLow).toBeGreaterThan(mid.ciHigh - mid.ciLow);

    const flat = reduceRt(RT_INIT, { type: 'setPreset', preset: 'flat' });
    expect(viewRt(flat).fit.pSlope).toBeGreaterThan(0.2);

    const added = reduceRt(RT_INIT, { type: 'addPoint', p: { x: 9, y: 60 } });
    expect(added.points).toHaveLength(9);
    expect(reduceRt(added, { type: 'reset' })).toEqual(RT_INIT);
  });

  test('Resampling playground builds bootstrap percentile CIs and exact C(12, 6) permutation p-value', () => {
    const boot = viewBootstrap(RS_INIT);
    expect(boot.res.observed).toBeCloseTo(26.1667, 3);
    expect(boot.res.ciLow).toBeLessThan(boot.res.observed);
    expect(boot.res.ciHigh).toBeGreaterThan(boot.res.observed);

    const med = reduceRs(reduceRs(RS_INIT, { type: 'toggleSkewed' }), { type: 'setStat', stat: 'median' });
    const skewedMean = reduceRs(RS_INIT, { type: 'toggleSkewed' });
    expect(viewBootstrap(med).res.observed).toBeLessThan(viewBootstrap(skewedMean).res.observed);

    const perm = viewPermutation(RS_INIT);
    expect(perm.exact.totalSplits).toBe(924);
    expect(perm.exact.pValue).toBeCloseTo(4 / 924, 6);
    expect(reduceRs(skewedMean, { type: 'reset' })).toEqual(RS_INIT);
  });
});
