// State and view calculation for "Maximum likelihood estimation".

import { clamp, type Domain } from '../components/plot/geometry';
import type { PlotPath, PlotPoint } from '../components/plot/Plot2D';
import {
  bernoulliFisherInfo,
  bernoulliLikelihoodCurve,
  bernoulliLogLikelihood,
  gaussianLogLikelihood,
  gaussianMle,
} from '../ml/inference';

export type MleMode = 'bernoulli' | 'gaussian';

export type State = {
  mode: MleMode;
  n: number;
  k: number;
  pGuess: number;
  muGuess: number;
  sigmaGuess: number;
};

export type Action =
  | { type: 'reset' }
  | { type: 'setMode'; mode: MleMode }
  | { type: 'setN'; n: number }
  | { type: 'setK'; k: number }
  | { type: 'setPGuess'; p: number }
  | { type: 'setMuGuess'; mu: number }
  | { type: 'setSigmaGuess'; sigma: number };

export const GAUSSIAN_SAMPLE = [12, 14, 15, 16, 18, 18, 22, 25, 31];
export const N_RANGE: Domain = [5, 50];
export const P_GUESS_RANGE: Domain = [0.05, 0.95];
export const MU_RANGE: Domain = [12, 26];
export const SIGMA_RANGE: Domain = [2, 12];

export const INITIAL: State = {
  mode: 'bernoulli',
  n: 20,
  k: 14,
  pGuess: 0.5,
  muGuess: 17.0,
  sigmaGuess: 6.0,
};

export function reduce(state: State, action: Action): State {
  switch (action.type) {
    case 'reset':
      return INITIAL;
    case 'setMode':
      return { ...state, mode: action.mode };
    case 'setN': {
      if (!Number.isFinite(action.n)) return state;
      const n = Math.round(clamp(action.n, N_RANGE));
      const k = Math.min(n - 1, Math.max(1, state.k));
      return { ...state, n, k };
    }
    case 'setK': {
      if (!Number.isFinite(action.k)) return state;
      const k = Math.round(clamp(action.k, [1, state.n - 1]));
      return { ...state, k };
    }
    case 'setPGuess':
      return Number.isFinite(action.p) ? { ...state, pGuess: clamp(action.p, P_GUESS_RANGE) } : state;
    case 'setMuGuess':
      return Number.isFinite(action.mu) ? { ...state, muGuess: clamp(action.mu, MU_RANGE) } : state;
    case 'setSigmaGuess':
      return Number.isFinite(action.sigma) ? { ...state, sigmaGuess: clamp(action.sigma, SIGMA_RANGE) } : state;
  }
}

export type MleView = {
  paths: PlotPath[];
  points: PlotPoint[];
  xDomain: Domain;
  yDomain: Domain;
  xLabel: string;
  yLabel: string;
  mleValue: string;
  peakLl: number;
  guessLl: number;
  llGap: number;
  seEstimate: number;
  extraLabel: string;
  extraValue: string;
  ariaLabel: string;
};

export function view(state: State): MleView {
  if (state.mode === 'bernoulli') {
    const pHat = state.k / state.n;
    const peakLl = bernoulliLogLikelihood(state.k, state.n, pHat)!;
    const guessLl = bernoulliLogLikelihood(state.k, state.n, state.pGuess)!;
    const info = bernoulliFisherInfo(state.n, pHat)!;
    const seEstimate = Math.sqrt(1 / info);
    const curve = bernoulliLikelihoodCurve(state.k, state.n, 90);
    const curvePoints = curve.map((c) => ({ x: c.p, y: c.logLikelihood }));
    const minY = Math.max(peakLl - 14, Math.min(...curvePoints.map((pt) => pt.y)));
    const maxY = peakLl + Math.max(0.8, (peakLl - minY) * 0.14);

    // Quadratic Fisher approximation centered at pHat
    const approxPoints = curve
      .map((c) => ({
        x: c.p,
        y: peakLl - 0.5 * info * (c.p - pHat) ** 2,
      }))
      .filter((pt) => pt.y >= minY);

    return {
      paths: [
        { id: 'll-curve', points: curvePoints.map((pt) => ({ x: pt.x, y: Math.max(minY, pt.y) })), series: 0, label: 'Log-likelihood ℓ(p)' },
        { id: 'fisher-quad', points: approxPoints, series: 2, label: 'Fisher curvature fit', thin: true },
      ],
      points: [
        { x: pHat, y: peakLl, series: 1, shape: 'star', ring: true },
        { x: state.pGuess, y: Math.max(minY, guessLl), series: 3, shape: 'diamond' },
      ],
      xDomain: [0.02, 0.98],
      yDomain: [minY, maxY],
      xLabel: 'Trial parameter p',
      yLabel: 'Log-likelihood ℓ(p)',
      mleValue: `p̂ = ${pHat.toFixed(3)}`,
      peakLl,
      guessLl,
      llGap: Math.max(0, peakLl - guessLl),
      seEstimate,
      extraLabel: 'Fisher information I(p̂)',
      extraValue: info.toFixed(2),
      ariaLabel: `Bernoulli log-likelihood curve for ${state.k} successes in ${state.n} tries peaking at p = ${pHat.toFixed(3)}`,
    };
  }

  const fit = gaussianMle(GAUSSIAN_SAMPLE)!;
  const guessLl = gaussianLogLikelihood(GAUSSIAN_SAMPLE, state.muGuess, state.sigmaGuess)!;
  const grid = Array.from({ length: 71 }, (_, i) => MU_RANGE[0] + ((MU_RANGE[1] - MU_RANGE[0]) * i) / 70);
  const peakSlice = grid.map((mu) => ({
    x: mu,
    y: gaussianLogLikelihood(GAUSSIAN_SAMPLE, mu, fit.sigmaMle)!,
  }));
  const guessSigmaSlice = grid.map((mu) => ({
    x: mu,
    y: gaussianLogLikelihood(GAUSSIAN_SAMPLE, mu, state.sigmaGuess)!,
  }));
  const allY = [...peakSlice, ...guessSigmaSlice].map((pt) => pt.y);
  const minY = Math.min(...allY) - 1;
  const maxY = fit.logLikelihood + 1.5;

  return {
    paths: [
      { id: 'll-opt-sigma', points: peakSlice, series: 0, label: `At MLE σ̂ = ${fit.sigmaMle.toFixed(2)}` },
      { id: 'll-guess-sigma', points: guessSigmaSlice, series: 2, label: `At your σ = ${state.sigmaGuess.toFixed(1)}`, thin: true },
    ],
    points: [
      { x: fit.muHat, y: fit.logLikelihood, series: 1, shape: 'star', ring: true },
      { x: state.muGuess, y: guessLl, series: 3, shape: 'diamond' },
    ],
    xDomain: MU_RANGE,
    yDomain: [minY, maxY],
    xLabel: 'Trial mean μ',
    yLabel: 'Log-likelihood ℓ(μ, σ)',
    mleValue: `μ̂ = ${fit.muHat.toFixed(1)}, σ̂ = ${fit.sigmaMle.toFixed(2)}`,
    peakLl: fit.logLikelihood,
    guessLl,
    llGap: Math.max(0, fit.logLikelihood - guessLl),
    seEstimate: fit.sigmaMle / Math.sqrt(GAUSSIAN_SAMPLE.length),
    extraLabel: 'Sample s (n−1) vs σ̂ (n)',
    extraValue: `${fit.sUnbiased.toFixed(2)} vs ${fit.sigmaMle.toFixed(2)}`,
    ariaLabel: `Gaussian log-likelihood slice peaking at mean ${fit.muHat.toFixed(1)} and MLE spread ${fit.sigmaMle.toFixed(2)}`,
  };
}
