import { describe, expect, test } from 'vitest';
import fixture from '../fixtures/advanced.json';
import {
  binnedMutualInformation,
  chronologicalSplit,
  forecastMae,
  generateMiDataset,
  generateTimeSeries,
  klDivergence,
  MASS_COVERING_OPT,
  maxEntropyUniform,
  maxEntropyWithMean,
  MODE_SEEKING_OPT,
  movingAverageForecast,
  mutualInformationFromJoint,
  naiveForecast,
  pearsonR,
  sampleAutocorrelation,
  shannonEntropy,
  VARIATIONAL_LOG_Z,
  variationalMetrics,
} from '../../src/ml/advanced';

describe('Milestone 12 advanced foundations verified against SciPy, scikit-learn and statsmodels', () => {
  test('information theory: entropy, KL asymmetry, constrained MaxEnt and mutual information', () => {
    const it = fixture.infoTheory;
    expect(shannonEntropy(it.p, 2)).toBeCloseTo(it.hP, 10);
    expect(klDivergence(it.p, it.q, 2)).toBeCloseTo(it.klPQ, 10);
    expect(klDivergence(it.q, it.p, 2)).toBeCloseTo(it.klQP, 10);
    expect(klDivergence(it.p, it.q, 2)).not.toBeCloseTo(klDivergence(it.q, it.p, 2), 3);

    const uniform = maxEntropyUniform(4);
    expect(shannonEntropy(uniform, 2)).toBeCloseTo(2, 10);

    const maxent = maxEntropyWithMean(4, 2.0);
    maxent.forEach((v, i) => expect(v).toBeCloseTo(it.maxentMean2[i], 10));
    expect(shannonEntropy(maxent, 2)).toBeCloseTo(it.maxentMean2Entropy, 10);
    expect(shannonEntropy(maxent, 2)).toBeLessThan(shannonEntropy(uniform, 2));

    expect(mutualInformationFromJoint(it.jointTable, 2)).toBeCloseTo(it.jointMiBits, 10);

    // Zero support in Q makes KL(P || Q) undefined (NaN -> UI prints "not defined")
    expect(Number.isNaN(klDivergence([0.5, 0.5], [1, 0], 2))).toBe(true);
    expect(klDivergence([1, 0], [0.5, 0.5], 2)).toBeCloseTo(1, 10);

    // Non-linear U-curve has near-zero Pearson r but strong mutual information
    const uCurve = generateMiDataset('u-curve', 0.08, 120, 42);
    expect(Math.abs(pearsonR(uCurve.xs, uCurve.ys))).toBeLessThan(0.15);
    expect(binnedMutualInformation(uCurve.xs, uCurve.ys, 6, 2)).toBeGreaterThan(0.8);
  });

  test('time-series foundations: ACF matches statsmodels and chronological forecasts match fixture', () => {
    const ts = fixture.timeSeries;
    const acf = sampleAutocorrelation(ts.series, 6);
    expect(acf).toHaveLength(6);
    acf.forEach((v, i) => expect(v).toBeCloseTo(ts.acf6[i], 10));

    const split = chronologicalSplit(ts.series, 4);
    expect(split.train).toEqual(ts.train);
    expect(split.test).toEqual(ts.test);

    const naive = naiveForecast(split.train, split.test.length);
    const ma3 = movingAverageForecast(split.train, 3, split.test.length);
    expect(forecastMae(split.test, naive)).toBeCloseTo(ts.naiveMae, 10);
    expect(forecastMae(split.test, ma3)).toBeCloseTo(ts.ma3Mae, 10);

    const rw = generateTimeSeries('random-walk', 60, 0.9, 0.08, 17);
    expect(rw).toHaveLength(60);
    expect(sampleAutocorrelation([2, 2, 2, 2], 2)).toEqual([0, 0]);
  });

  test('variational inference: ELBO = logZ - reverseKL and mode-seeking vs mass-covering presets match SciPy', () => {
    const vi = fixture.variational;
    expect(VARIATIONAL_LOG_Z).toBeCloseTo(vi.logZ, 12);

    const start = variationalMetrics(vi.start.mu, vi.start.sigma);
    expect(start.reverseKl).toBeCloseTo(vi.start.reverseKl, 10);
    expect(start.forwardKl).toBeCloseTo(vi.start.forwardKl, 10);
    expect(start.elbo).toBeCloseTo(vi.start.elbo, 10);
    expect(start.elbo).toBeLessThanOrEqual(start.logZ + 1e-12);

    const modeOpt = variationalMetrics(vi.modeSeekingOpt.mu, vi.modeSeekingOpt.sigma);
    expect(modeOpt.reverseKl).toBeCloseTo(vi.modeSeekingOpt.reverseKl, 10);
    expect(modeOpt.forwardKl).toBeCloseTo(vi.modeSeekingOpt.forwardKl, 10);
    expect(modeOpt.elbo).toBeCloseTo(vi.modeSeekingOpt.elbo, 10);

    const massOpt = variationalMetrics(vi.massCoveringOpt.mu, vi.massCoveringOpt.sigma);
    expect(massOpt.reverseKl).toBeCloseTo(vi.massCoveringOpt.reverseKl, 10);
    expect(massOpt.forwardKl).toBeCloseTo(vi.massCoveringOpt.forwardKl, 10);
    expect(massOpt.elbo).toBeCloseTo(vi.massCoveringOpt.elbo, 10);

    const presetMode = variationalMetrics(MODE_SEEKING_OPT.mu, MODE_SEEKING_OPT.sigma);
    const presetMass = variationalMetrics(MASS_COVERING_OPT.mu, MASS_COVERING_OPT.sigma);
    expect(presetMode.reverseKl).toBeLessThan(presetMass.reverseKl);
    expect(presetMass.forwardKl).toBeLessThan(presetMode.forwardKl);
  });
});
