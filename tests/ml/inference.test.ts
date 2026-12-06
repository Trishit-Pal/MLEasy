import { describe, expect, test } from 'vitest';
import fixture from '../fixtures/inference.json';
import {
  benjaminiHochberg,
  bernoulliFisherInfo,
  bernoulliLikelihoodCurve,
  bernoulliLogLikelihood,
  bootstrapStatistic,
  chiSquareCdf,
  chiSquareContingency2x2,
  chiSquarePdf,
  chiSquareQuantile,
  confidenceIntervalT,
  exactPermutationTwoSample,
  fCdf,
  fitSimpleOlsInference,
  fPdf,
  gaussianLogLikelihood,
  gaussianMle,
  mannWhitneyU,
  normalQuantile,
  permutationTestDiff,
  proportionCi,
  regressionBands,
  simulateConfidenceIntervals,
  simulateMultipleTests,
  studentTCdf,
  studentTPdf,
  studentTQuantile,
  tTestOneSample,
  welchTTest,
  zTestOneSample,
} from '../../src/ml/inference';

describe('normal quantiles and sampling distributions against SciPy', () => {
  test('normalQuantile matches scipy.stats.norm.ppf', () => {
    fixture.quantiles.probs.forEach((p, i) => {
      expect(normalQuantile(p)).toBeCloseTo(fixture.quantiles.normalPpf[i], 10);
    });
    expect(() => normalQuantile(0)).toThrow(RangeError);
    expect(() => normalQuantile(1)).toThrow(RangeError);
  });

  test('studentTPdf, studentTCdf and studentTQuantile match scipy.stats.t', () => {
    for (const row of fixture.studentT) {
      row.xs.forEach((x, i) => {
        expect(studentTPdf(x, row.df)).toBeCloseTo(row.pdf[i], 10);
        expect(studentTCdf(x, row.df)).toBeCloseTo(row.cdf[i], 10);
      });
      row.probs.forEach((p, i) => {
        expect(studentTQuantile(p, row.df)).toBeCloseTo(row.ppf[i], 8);
      });
    }
    expect(studentTQuantile(0.5, 5)).toBe(0);
  });

  test('chiSquarePdf, chiSquareCdf and chiSquareQuantile match scipy.stats.chi2', () => {
    for (const row of fixture.chiSquare) {
      row.xs.forEach((x, i) => {
        expect(chiSquarePdf(x, row.df)).toBeCloseTo(row.pdf[i], 10);
        expect(chiSquareCdf(x, row.df)).toBeCloseTo(row.cdf[i], 10);
      });
      row.probs.forEach((p, i) => {
        expect(chiSquareQuantile(p, row.df)).toBeCloseTo(row.ppf[i], 8);
      });
    }
    expect(chiSquareCdf(-1, 3)).toBe(0);
    expect(chiSquarePdf(0, 2)).toBe(0.5);
  });

  test('fPdf and fCdf match scipy.stats.f', () => {
    for (const row of fixture.fDist) {
      row.xs.forEach((x, i) => {
        expect(fPdf(x, row.dfn, row.dfd)).toBeCloseTo(row.pdf[i], 10);
        expect(fCdf(x, row.dfn, row.dfd)).toBeCloseTo(row.cdf[i], 10);
      });
    }
    expect(fPdf(-0.5, 2, 5)).toBe(0);
    expect(fCdf(0, 2, 5)).toBe(0);
  });
});

describe('MLE, confidence intervals and hypothesis tests against SciPy and statsmodels', () => {
  test('Bernoulli and Gaussian MLE match closed-form and SciPy logpdf', () => {
    const b = fixture.mle.bernoulli;
    b.ps.forEach((p, i) => {
      expect(bernoulliLogLikelihood(b.k, b.n, p)).toBeCloseTo(b.logLikelihoods[i], 10);
    });
    const info = bernoulliFisherInfo(b.n, b.pHat)!;
    expect(info).toBeCloseTo(b.fisherInfo, 10);
    expect(Math.sqrt(1 / info)).toBeCloseTo(b.se, 10);
    expect(bernoulliLikelihoodCurve(b.k, b.n, 40).length).toBe(39);

    const g = fixture.mle.gaussian;
    const fit = gaussianMle(g.values)!;
    expect(fit.muHat).toBeCloseTo(g.muHat, 10);
    expect(fit.sigmaMle).toBeCloseTo(g.sigmaMle, 10);
    expect(fit.sUnbiased).toBeCloseTo(g.sUnbiased, 10);
    expect(fit.logLikelihood).toBeCloseTo(g.logLikelihood, 10);
    expect(gaussianLogLikelihood([1, 2], 1, 0)).toBeNull();
  });

  test('Student-t and proportion CIs match SciPy and statsmodels', () => {
    const ci = fixture.confidenceIntervals;
    for (const confStr of ['0.9', '0.95', '0.99'] as const) {
      const res = confidenceIntervalT(ci.sample, Number(confStr))!;
      expect(res.mean).toBeCloseTo(ci.mean, 10);
      expect(res.sd).toBeCloseTo(ci.sd, 10);
      expect(res.se).toBeCloseTo(ci.sem, 10);
      expect(res.low).toBeCloseTo(ci.tIntervals[confStr].low, 8);
      expect(res.high).toBeCloseTo(ci.tIntervals[confStr].high, 8);
    }

    const prop = proportionCi(ci.proportion.k, ci.proportion.n, 1 - ci.proportion.alpha)!;
    expect(prop.wald[0]).toBeCloseTo(ci.proportion.wald[0], 10);
    expect(prop.wald[1]).toBeCloseTo(ci.proportion.wald[1], 10);
    expect(prop.wilson[0]).toBeCloseTo(ci.proportion.wilson[0], 10);
    expect(prop.wilson[1]).toBeCloseTo(ci.proportion.wilson[1], 10);

    const sim = simulateConfidenceIntervals({ mu: 10, sigma: 2, n: 15, trials: 200, confidence: 0.95, seed: 7 });
    expect(sim.intervals).toHaveLength(200);
    expect(sim.coverage).toBeGreaterThan(0.85);
  });

  test('z-test, t-test, Welch t-test, Mann-Whitney U, chi-square and Benjamini-Hochberg match references', () => {
    const ht = fixture.hypothesisTests;
    const zRes = zTestOneSample({
      xBar: ht.zTest.xBar,
      mu0: ht.zTest.mu0,
      sigma: ht.zTest.sigma,
      n: ht.zTest.n,
      alpha: ht.zTest.alpha,
    });
    expect(zRes.z).toBeCloseTo(ht.zTest.z, 10);
    expect(zRes.pValue).toBeCloseTo(ht.zTest.pValue, 10);
    expect(zRes.power).toBeCloseTo(ht.zTest.power, 10);

    const t1 = tTestOneSample(ht.tOneSample.values, ht.tOneSample.mu0)!;
    expect(t1.t).toBeCloseTo(ht.tOneSample.t, 10);
    expect(t1.df).toBeCloseTo(ht.tOneSample.df, 10);
    expect(t1.pValue).toBeCloseTo(ht.tOneSample.pValue, 10);

    const welch = welchTTest(ht.welchTwoSample.a, ht.welchTwoSample.b)!;
    expect(welch.t).toBeCloseTo(ht.welchTwoSample.t, 10);
    expect(welch.df).toBeCloseTo(ht.welchTwoSample.df, 10);
    expect(welch.pValue).toBeCloseTo(ht.welchTwoSample.pValue, 10);

    const mw = mannWhitneyU(ht.mannWhitney.a, ht.mannWhitney.b)!;
    expect(mw.uA).toBeCloseTo(ht.mannWhitney.u, 10);
    expect(mw.pValue).toBeCloseTo(ht.mannWhitney.pValue, 10);

    const table = ht.chiSquare2x2.table as [[number, number], [number, number]];
    const chi = chiSquareContingency2x2(table)!;
    expect(chi.chi2).toBeCloseTo(ht.chiSquare2x2.chi2, 10);
    expect(chi.df).toBe(ht.chiSquare2x2.df);
    expect(chi.pValue).toBeCloseTo(ht.chiSquare2x2.pValue, 10);

    const bh = benjaminiHochberg(ht.benjaminiHochberg.pValues, ht.benjaminiHochberg.alpha);
    bh.adjusted.forEach((q, i) => {
      expect(q).toBeCloseTo(ht.benjaminiHochberg.adjusted[i], 10);
      expect(bh.rejected[i]).toBe(ht.benjaminiHochberg.rejected[i]);
    });

    const multi = simulateMultipleTests({ totalTests: 40, trueEffects: 6, effectSizeZ: 3, alpha: 0.05, seed: 11 });
    expect(multi.rows).toHaveLength(40);
    expect(multi.counts.bonfFalsePositives).toBeLessThanOrEqual(multi.counts.rawFalsePositives);
  });

  test('OLS regression inference table matches statsmodels OLS', () => {
    const rt = fixture.regressionTable;
    const fit = fitSimpleOlsInference(rt.x, rt.y, 0.95)!;
    expect(fit.intercept).toBeCloseTo(rt.intercept, 10);
    expect(fit.slope).toBeCloseTo(rt.slope, 10);
    expect(fit.seIntercept).toBeCloseTo(rt.seIntercept, 10);
    expect(fit.seSlope).toBeCloseTo(rt.seSlope, 10);
    expect(fit.tIntercept).toBeCloseTo(rt.tIntercept, 10);
    expect(fit.tSlope).toBeCloseTo(rt.tSlope, 10);
    expect(fit.pIntercept).toBeCloseTo(rt.pIntercept, 10);
    expect(fit.pSlope).toBeCloseTo(rt.pSlope, 10);
    expect(fit.ciIntercept[0]).toBeCloseTo(rt.ciIntercept[0], 8);
    expect(fit.ciIntercept[1]).toBeCloseTo(rt.ciIntercept[1], 8);
    expect(fit.ciSlope[0]).toBeCloseTo(rt.ciSlope[0], 8);
    expect(fit.ciSlope[1]).toBeCloseTo(rt.ciSlope[1], 8);
    expect(fit.rSquared).toBeCloseTo(rt.rSquared, 10);
    expect(fit.adjRSquared).toBeCloseTo(rt.adjRSquared, 10);
    expect(fit.fStat).toBeCloseTo(rt.fStat, 10);
    expect(fit.fPValue).toBeCloseTo(rt.fPValue, 10);
    expect(fit.sigmaHat).toBeCloseTo(rt.sigmaHat, 10);

    const bands = regressionBands(rt.x, rt.y, [1, 4.5, 8], 0.95)!;
    expect(bands[1].ciHigh - bands[1].ciLow).toBeLessThan(bands[0].ciHigh - bands[0].ciLow);
    expect(bands[0].piHigh - bands[0].piLow).toBeGreaterThan(bands[0].ciHigh - bands[0].ciLow);
  });

  test('bootstrap and exact permutation tests match reference values', () => {
    const bp = fixture.bootstrapPermutation;
    const exact = exactPermutationTwoSample(bp.groupA, bp.groupB)!;
    expect(exact.observedDiff).toBeCloseTo(bp.observedDiff, 10);
    expect(exact.totalSplits).toBe(bp.exactPermutationCount);
    expect(exact.pValue).toBeCloseTo(bp.exactPermutationP, 10);

    const boot = bootstrapStatistic(bp.groupA, 'mean', 800, 42)!;
    expect(boot.observed).toBeCloseTo(bp.meanA, 10);
    const theoreticalBootSe = bp.seA * Math.sqrt((bp.groupA.length - 1) / bp.groupA.length);
    expect(boot.se).toBeCloseTo(theoreticalBootSe, 1);

    const mc = permutationTestDiff(bp.groupA, bp.groupB, 1000, 42)!;
    expect(mc.observedDiff).toBeCloseTo(bp.observedDiff, 10);
    expect(mc.pValue).toBeCloseTo(bp.exactPermutationP, 1);
  });
});
