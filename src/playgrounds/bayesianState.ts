// State and view calculation for "Bayesian inference".

import { clamp, type Domain } from '../components/plot/geometry';
import type { PlotPath, PlotPoint } from '../components/plot/Plot2D';
import { betaBinomialPosterior, betaCurve } from '../ml/experiments';
import { proportionCi } from '../ml/inference';

export type PriorPreset = 'flat' | 'weak' | 'strongLow';

export type State = {
  alpha0: number;
  beta0: number;
  n: number;
  k: number;
};

export type Action =
  | { type: 'reset' }
  | { type: 'setPreset'; preset: PriorPreset }
  | { type: 'setAlpha0'; alpha0: number }
  | { type: 'setBeta0'; beta0: number }
  | { type: 'setN'; n: number }
  | { type: 'setK'; k: number };

export const PRIOR_RANGE: Domain = [1, 20];
export const N_RANGE: Domain = [1, 60];

export const INITIAL: State = {
  alpha0: 2,
  beta0: 2,
  n: 20,
  k: 14,
};

export function activePriorPreset(state: State): PriorPreset | null {
  if (state.alpha0 === 1 && state.beta0 === 1) return 'flat';
  if (state.alpha0 === 2 && state.beta0 === 2) return 'weak';
  if (state.alpha0 === 6 && state.beta0 === 14) return 'strongLow';
  return null;
}

export function reduce(state: State, action: Action): State {
  switch (action.type) {
    case 'reset':
      return INITIAL;
    case 'setPreset':
      if (action.preset === 'flat') return { ...state, alpha0: 1, beta0: 1 };
      if (action.preset === 'weak') return { ...state, alpha0: 2, beta0: 2 };
      return { ...state, alpha0: 6, beta0: 14 };
    case 'setAlpha0':
      return Number.isFinite(action.alpha0) ? { ...state, alpha0: Math.round(clamp(action.alpha0, PRIOR_RANGE)) } : state;
    case 'setBeta0':
      return Number.isFinite(action.beta0) ? { ...state, beta0: Math.round(clamp(action.beta0, PRIOR_RANGE)) } : state;
    case 'setN': {
      if (!Number.isFinite(action.n)) return state;
      const n = Math.round(clamp(action.n, N_RANGE));
      return { ...state, n, k: Math.min(n, state.k) };
    }
    case 'setK':
      return Number.isFinite(action.k) ? { ...state, k: Math.round(clamp(action.k, [0, state.n])) } : state;
  }
}

export function view(state: State) {
  const post = betaBinomialPosterior({
    alpha0: state.alpha0,
    beta0: state.beta0,
    successes: state.k,
    trials: state.n,
    confidence: 0.95,
  });
  const freq = proportionCi(state.k, state.n, 0.95)!;

  const priorPts = betaCurve(state.alpha0, state.beta0, 80).map((c) => ({ x: c.x, y: c.density }));
  const likePts = betaCurve(state.k + 1, state.n - state.k + 1, 80).map((c) => ({ x: c.x, y: c.density }));
  const postPts = betaCurve(post.alphaPost, post.betaPost, 80).map((c) => ({ x: c.x, y: c.density }));

  const maxY = Math.max(2, ...priorPts.map((p) => p.y), ...likePts.map((p) => p.y), ...postPts.map((p) => p.y));
  const paths: PlotPath[] = [
    { id: 'prior-curve', points: priorPts, series: 2, label: `Prior Beta(${state.alpha0}, ${state.beta0})`, thin: true },
    { id: 'likelihood-curve', points: likePts, series: 3, label: `Normalized likelihood (${state.k}/${state.n})`, thin: true },
    { id: 'post-curve', points: postPts, series: 0, label: `Posterior Beta(${post.alphaPost}, ${post.betaPost})` },
    { id: 'ci-lo', points: [{ x: post.ci[0], y: 0 }, { x: post.ci[0], y: maxY * 0.55 }], series: 1, label: '95% credible bounds', thin: true },
    { id: 'ci-hi', points: [{ x: post.ci[1], y: 0 }, { x: post.ci[1], y: maxY * 0.55 }], series: 1, label: '', thin: true },
  ];
  const points: PlotPoint[] = post.mode !== null
    ? [{ x: post.mode, y: postPts.reduce((best, p) => (Math.abs(p.x - post.mode!) < Math.abs(best.x - post.mode!) ? p : best)).y, series: 1, shape: 'star', ring: true }]
    : [];

  return { post, freq, paths, points, yMax: maxY * 1.1 };
}
