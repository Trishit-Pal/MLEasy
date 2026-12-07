import { describe, expect, test } from 'vitest';
import fixture from '../fixtures/experiments.json';
import {
  abMdeForSampleSize,
  abSampleSizePerArm,
  bayesScreening,
  betaBinomialPosterior,
  betaCurve,
  binaryLogLoss,
  brierScore,
  calibrationBins,
  monteCarloPi,
  multiMetricFalseAlarm,
  precisionUnderPrevalence,
  rocAuc,
  scaleTemperature,
  simulateAaPeeking,
  stationaryDistribution,
  stepMarkovChain,
  twoProportionTest,
} from '../../src/ml/experiments';
import { betaPdf } from '../../src/ml/distributions';

describe('Markov chains, Bayesian inference, A/B testing and calibration against SciPy, statsmodels and scikit-learn', () => {
  test('Markov chain state evolution and stationary distribution match NumPy matrix powers & eigenvector', () => {
    const mk = fixture.markov;
    const hist = stepMarkovChain(mk.start, mk.matrix, 20);
    [1, 5, 20].forEach((step) => {
      const refStep = step === 1 ? mk.step1 : step === 5 ? mk.step5 : mk.step20;
      hist[step].forEach((v, i) => expect(v).toBeCloseTo(refStep[i], 10));
    });
    const pi = stationaryDistribution(mk.matrix);
    pi.forEach((v, i) => expect(v).toBeCloseTo(mk.stationary[i], 10));

    const mc = monteCarloPi(10000, 42);
    expect(Math.abs(mc.piEstimate - Math.PI)).toBeLessThan(3 * mc.stdError);
    expect(mc.piEstimate).toBeCloseTo(Math.PI, 1);
    expect(mc.stdError).toBeGreaterThan(0);
  });

  test('Beta-Binomial posterior, credible interval and total probability match SciPy', () => {
    const bay = fixture.bayesian;
    const post = betaBinomialPosterior({
      alpha0: bay.prior[0],
      beta0: bay.prior[1],
      successes: bay.k,
      trials: bay.n,
      confidence: 0.95,
    });
    expect(post.alphaPost).toBe(bay.posterior[0]);
    expect(post.betaPost).toBe(bay.posterior[1]);
    expect(post.mean).toBeCloseTo(bay.mean, 10);
    expect(post.mode).toBeCloseTo(bay.mode, 10);
    expect(post.variance).toBeCloseTo(bay.variance, 10);
    expect(post.ci[0]).toBeCloseTo(bay.ci95[0], 8);
    expect(post.ci[1]).toBeCloseTo(bay.ci95[1], 8);

    bay.xs.forEach((x, i) => {
      expect(betaPdf(x, post.alphaPost, post.betaPost)).toBeCloseTo(bay.pdf[i], 10);
    });
    expect(betaCurve(post.alphaPost, post.betaPost, 50)).toHaveLength(49);

    const flat = betaBinomialPosterior({ alpha0: 1, beta0: 1, successes: bay.k, trials: bay.n });
    expect(flat.mode).toBeCloseTo(bay.flatMode, 10);

    // Sequential invariance: two 10-trial batches match one 20-trial update
    const step1 = betaBinomialPosterior({ alpha0: 2, beta0: 2, successes: 7, trials: 10 });
    const step2 = betaBinomialPosterior({ alpha0: step1.alphaPost, beta0: step1.betaPost, successes: 7, trials: 10 });
    expect(step2.alphaPost).toBe(post.alphaPost);
    expect(step2.betaPost).toBe(post.betaPost);

    const tp = bayesScreening(
      bay.totalProbability.prevalence,
      bay.totalProbability.sensitivity,
      bay.totalProbability.fpr,
    );
    expect(tp.pPositive).toBeCloseTo(bay.totalProbability.pPositive, 10);
    expect(tp.pDiseaseGivenPositive).toBeCloseTo(bay.totalProbability.pDiseaseGivenPositive, 10);
  });

  test('A/B testing sample size, MDE, z-test and multi-metric false alarm match SciPy and statsmodels', () => {
    const ab = fixture.abTesting;
    const sz = abSampleSizePerArm({
      p0: ab.sampleSize.p0,
      mde: ab.sampleSize.mde,
      alpha: ab.sampleSize.alpha,
      power: ab.sampleSize.power,
    });
    expect(sz.nExact).toBeCloseTo(ab.sampleSize.nExact, 8);
    expect(sz.nPerArm).toBe(ab.sampleSize.nPerArm);

    const mde = abMdeForSampleSize({
      nPerArm: 4000,
      p0: ab.sampleSize.p0,
      alpha: ab.sampleSize.alpha,
      power: ab.sampleSize.power,
    });
    expect(mde).toBeCloseTo(ab.mdeAt4000, 6);

    const res = twoProportionTest({
      nA: ab.experiment.nA,
      kA: ab.experiment.kA,
      nB: ab.experiment.nB,
      kB: ab.experiment.kB,
    });
    expect(res.diff).toBeCloseTo(ab.experiment.diff, 10);
    expect(res.zStat).toBeCloseTo(ab.experiment.zStat, 9);
    expect(res.pValue).toBeCloseTo(ab.experiment.pValue, 9);
    expect(res.ci[0]).toBeCloseTo(ab.experiment.ci95[0], 9);
    expect(res.ci[1]).toBeCloseTo(ab.experiment.ci95[1], 9);

    const mm = multiMetricFalseAlarm(ab.multipleMetrics.m, ab.multipleMetrics.alpha);
    expect(mm.expectedFalseWins).toBeCloseTo(ab.multipleMetrics.expectedFalseWins, 10);
    expect(mm.anyFalseWinProb).toBeCloseTo(ab.multipleMetrics.anyFalseWinProb, 10);

    const peek = simulateAaPeeking({ looks: 10, experiments: 300, usersPerLook: 40, baseRate: 0.1, alpha: 0.05, seed: 11 });
    expect(peek.naiveFalseWinRate).toBeGreaterThan(0.1);
    expect(peek.sequentialFalseWinRate).toBeLessThanOrEqual(peek.naiveFalseWinRate);
  });

  test('ROC AUC, Brier score, log loss, calibration bins and prevalence precision match scikit-learn', () => {
    const rc = fixture.rocCalibration;
    const cal = scaleTemperature(rc.pOver, 2.0);
    cal.forEach((v, i) => expect(v).toBeCloseTo(rc.pCalib[i], 10));

    expect(rocAuc(rc.yTrue, rc.pOver)).toBeCloseTo(rc.aucOver, 10);
    expect(rocAuc(rc.yTrue, cal)).toBeCloseTo(rc.aucCalib, 10);
    expect(brierScore(rc.yTrue, rc.pOver)).toBeCloseTo(rc.brierOver, 10);
    expect(brierScore(rc.yTrue, cal)).toBeCloseTo(rc.brierCalib, 10);
    expect(binaryLogLoss(rc.yTrue, rc.pOver)).toBeCloseTo(rc.logLossOver, 10);
    expect(binaryLogLoss(rc.yTrue, cal)).toBeCloseTo(rc.logLossCalib, 10);

    const bOver = calibrationBins(rc.yTrue, rc.pOver, 3);
    bOver.probPred.forEach((v, i) => expect(v).toBeCloseTo(rc.binsOver.probPred[i], 10));
    bOver.probTrue.forEach((v, i) => expect(v).toBeCloseTo(rc.binsOver.probTrue[i], 10));

    const bCal = calibrationBins(rc.yTrue, cal, 3);
    bCal.probPred.forEach((v, i) => expect(v).toBeCloseTo(rc.binsCalib.probPred[i], 10));
    bCal.probTrue.forEach((v, i) => expect(v).toBeCloseTo(rc.binsCalib.probTrue[i], 10));

    const prev50 = precisionUnderPrevalence(rc.imbalance.tpr, rc.imbalance.fpr, 0.5);
    const prev01 = precisionUnderPrevalence(rc.imbalance.tpr, rc.imbalance.fpr, 0.01);
    expect(prev50.precision).toBeCloseTo(rc.imbalance.precisionAt50, 10);
    expect(prev01.precision).toBeCloseTo(rc.imbalance.precisionAt1, 10);
  });
});
