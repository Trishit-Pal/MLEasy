import { describe, expect, test } from 'vitest';
import {
  INITIAL as MK_INIT,
  reduce as reduceMk,
  viewChain,
  viewMonteCarlo,
} from '../../src/playgrounds/markovState';
import {
  INITIAL as BAY_INIT,
  reduce as reduceBay,
  view as viewBay,
} from '../../src/playgrounds/bayesianState';
import {
  INITIAL as AB_INIT,
  reduce as reduceAb,
  viewPlan,
  viewRun,
} from '../../src/playgrounds/abTestingState';
import {
  INITIAL as AP_INIT,
  reduce as reduceAp,
  viewMetrics,
  viewPeeking,
} from '../../src/playgrounds/abPitfallsState';
import {
  INITIAL as RC_INIT,
  reduce as reduceRc,
  viewCalibration,
  viewImbalance,
} from '../../src/playgrounds/rocCalibrationState';

describe('Milestone 11 playground states and views', () => {
  test('Markov and Monte Carlo playground reaches exact stationary distribution regardless of start state', () => {
    const s0 = viewChain(reduceMk(MK_INIT, { type: 'setStep', step: 20 }));
    const s2 = viewChain(reduceMk(reduceMk(MK_INIT, { type: 'setStartState', start: 2 }), { type: 'setStep', step: 20 }));
    s0.current.forEach((v, i) => {
      expect(v).toBeCloseTo(s0.stationary[i], 3);
      expect(s2.current[i]).toBeCloseTo(s0.stationary[i], 3);
    });
    const mc = viewMonteCarlo(reduceMk(MK_INIT, { type: 'setDartCount', count: 2500 }));
    expect(mc.sim.piEstimate).toBeCloseTo(Math.PI, 1);
  });

  test('Bayesian playground computes conjugate Beta(16, 8) posterior and equals MLE on flat prior', () => {
    const post = viewBay(BAY_INIT);
    expect(post.post.alphaPost).toBe(16);
    expect(post.post.betaPost).toBe(8);
    expect(post.post.mode).toBeCloseTo(15 / 22, 6);

    const flat = viewBay(reduceBay(BAY_INIT, { type: 'setPreset', preset: 'flat' }));
    expect(flat.post.mode).toBeCloseTo(flat.post.mle, 6);
  });

  test('A/B testing playground matches 3841 sizing and ~4x half-MDE rule', () => {
    const plan = viewPlan(AB_INIT);
    expect(plan.sized.nPerArm).toBe(3841);
    expect(plan.ratio).toBeCloseTo(3.84, 1);

    const sim = viewRun(reduceAb(AB_INIT, { type: 'setMode', mode: 'run' }));
    expect(sim.nPerArm).toBe(3841);
    expect(sim.test.pValue).toBeLessThan(0.05);
  });

  test('A/B pitfalls playground exposes peeking inflation and 40.13% 10-metric alarm', () => {
    const peek = viewPeeking(AP_INIT);
    expect(peek.sim.naiveFalseWinRate).toBeGreaterThan(0.12);
    expect(peek.sim.sequentialFalseWinRate).toBeLessThanOrEqual(peek.sim.naiveFalseWinRate);

    const met = viewMetrics(reduceAp(AP_INIT, { type: 'setMetrics', metrics: 10 }));
    expect(met.res.anyFalseWinProb * 100).toBeCloseTo(40.13, 1);
    expect(reduceAp(reduceAp(AP_INIT, { type: 'setLooks', looks: 15 }), { type: 'reset' })).toEqual(AP_INIT);
  });

  test('ROC & calibration playground keeps ROC AUC fixed while temperature scaling lowers log loss', () => {
    const raw = viewCalibration(RC_INIT);
    const cal = viewCalibration(reduceRc(RC_INIT, { type: 'setTemperature', temp: 2.0 }));
    expect(cal.auc).toBeCloseTo(raw.auc, 6);
    expect(cal.loss).toBeLessThan(raw.loss);
    expect(cal.brier).toBeLessThan(raw.brier);

    const imb = viewImbalance(reduceRc(RC_INIT, { type: 'setPrevalence', prev: 0.01 }));
    expect(imb.stats.precision * 100).toBeCloseTo(15.38, 1);
  });
});
