// State and view helpers for "Confidence intervals".

import { clamp, type Domain } from '../components/plot/geometry';
import type { PlotPath, PlotPoint } from '../components/plot/Plot2D';
import { confidenceIntervalT, proportionCi, simulateConfidenceIntervals } from '../ml/inference';

export type CiMode = 'intervals' | 'proportion';
export type ConfidenceLevel = 0.9 | 0.95 | 0.99;

export type State = {
  mode: CiMode;
  confidence: ConfidenceLevel;
  n: number;
  sigma: number;
  seed: number;
  propN: number;
  propK: number;
};

export type Action =
  | { type: 'reset' }
  | { type: 'setMode'; mode: CiMode }
  | { type: 'setConfidence'; confidence: ConfidenceLevel }
  | { type: 'setN'; n: number }
  | { type: 'setSigma'; sigma: number }
  | { type: 'resample' }
  | { type: 'setPropN'; n: number }
  | { type: 'setPropK'; k: number };

export const TRUE_MU = 10;
export const TRIALS = 30;
export const N_RANGE: Domain = [5, 60];
export const SIGMA_RANGE: Domain = [1, 6];
export const PROP_N_RANGE: Domain = [10, 150];
export const COMMUTE_SAMPLE = [12, 14, 15, 16, 18, 18, 22, 25, 31];

export const INITIAL: State = {
  mode: 'intervals',
  confidence: 0.95,
  n: 15,
  sigma: 3,
  seed: 17,
  propN: 25,
  propK: 2,
};

export function reduce(state: State, action: Action): State {
  switch (action.type) {
    case 'reset':
      return INITIAL;
    case 'setMode':
      return { ...state, mode: action.mode };
    case 'setConfidence':
      return { ...state, confidence: action.confidence };
    case 'setN':
      return Number.isFinite(action.n) ? { ...state, n: Math.round(clamp(action.n, N_RANGE)) } : state;
    case 'setSigma':
      return Number.isFinite(action.sigma) ? { ...state, sigma: clamp(action.sigma, SIGMA_RANGE) } : state;
    case 'resample':
      return { ...state, seed: state.seed + 1 };
    case 'setPropN': {
      if (!Number.isFinite(action.n)) return state;
      const propN = Math.round(clamp(action.n, PROP_N_RANGE));
      return { ...state, propN, propK: Math.min(propN, state.propK) };
    }
    case 'setPropK':
      return Number.isFinite(action.k) ? { ...state, propK: Math.round(clamp(action.k, [0, state.propN])) } : state;
  }
}

export function viewIntervals(state: State) {
  const sim = simulateConfidenceIntervals({
    mu: TRUE_MU,
    sigma: state.sigma,
    n: state.n,
    trials: TRIALS,
    confidence: state.confidence,
    seed: state.seed,
  });

  const paths: PlotPath[] = [
    { id: 'true-mu', points: [{ x: TRUE_MU, y: 0 }, { x: TRUE_MU, y: TRIALS + 1 }], series: 3, label: `True μ = ${TRUE_MU}` },
  ];
  const points: PlotPoint[] = [];

  for (const row of sim.intervals) {
    paths.push({
      id: `ci-${row.id}`,
      points: [{ x: row.low, y: row.id }, { x: row.high, y: row.id }],
      series: row.covers ? 0 : 1,
      label: row.id === 1 ? 'Hits true μ' : '',
      thin: row.covers,
    });
    points.push({
      x: row.sampleMean,
      y: row.id,
      series: row.covers ? 0 : 1,
      shape: row.covers ? 'circle' : 'cross',
    });
  }

  const allEnds = sim.intervals.flatMap((r) => [r.low, r.high]);
  const span = Math.max(3, Math.ceil(Math.max(TRUE_MU - Math.min(...allEnds), Math.max(...allEnds) - TRUE_MU)));
  const commuteCi = confidenceIntervalT(COMMUTE_SAMPLE, state.confidence)!;

  return {
    sim,
    paths,
    points,
    xDomain: [TRUE_MU - span, TRUE_MU + span] as Domain,
    yDomain: [0, TRIALS + 1] as Domain,
    commuteCi,
  };
}

export function viewProportion(state: State) {
  const res = proportionCi(state.propK, state.propN, state.confidence)!;
  const waldClamped: [number, number] = [res.wald[0], res.wald[1]];
  const paths: PlotPath[] = [
    { id: 'zero-wall', points: [{ x: 0, y: 0.4 }, { x: 0, y: 2.6 }], series: 3, label: '0% bound', thin: true },
    { id: 'wald-bar', points: [{ x: waldClamped[0], y: 1.8 }, { x: waldClamped[1], y: 1.8 }], series: 1, label: 'Wald (normal)' },
    { id: 'wilson-bar', points: [{ x: res.wilson[0], y: 1.0 }, { x: res.wilson[1], y: 1.0 }], series: 0, label: 'Wilson score' },
  ];
  const points: PlotPoint[] = [
    { x: res.pHat, y: 1.8, series: 1, shape: 'circle' },
    { x: res.pHat, y: 1.0, series: 0, shape: 'diamond' },
  ];
  const minX = Math.min(-0.04, waldClamped[0] - 0.03);
  const maxX = Math.max(1.04, waldClamped[1] + 0.03);
  return {
    res,
    paths,
    points,
    xDomain: [minX, maxX] as Domain,
    yDomain: [0.4, 2.5] as Domain,
    waldOutOfBounds: res.wald[0] < 0 || res.wald[1] > 1,
  };
}
