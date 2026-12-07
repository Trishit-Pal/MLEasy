// State and view calculation for "Variational inference and multivariate methods".

import { clamp, type Domain } from '../components/plot/geometry';
import type { PlotPath, PlotPoint } from '../components/plot/Plot2D';
import {
  gaussianOnGrid,
  MASS_COVERING_OPT,
  MODE_SEEKING_OPT,
  targetPosteriorGrid,
  variationalMetrics,
} from '../ml/advanced';

export type ViPreset = 'wide' | 'mode' | 'mass';

export type State = {
  mu: number;
  sigma: number;
};

export type Action =
  | { type: 'reset' }
  | { type: 'setPreset'; preset: ViPreset }
  | { type: 'setMu'; mu: number }
  | { type: 'setSigma'; sigma: number };

export const MU_RANGE: Domain = [-3.5, 3.5];
export const SIGMA_RANGE: Domain = [0.3, 2.5];

export const INITIAL: State = {
  mu: 0.0,
  sigma: 1.5,
};

export function activeViPreset(state: State): ViPreset | null {
  if (Math.abs(state.mu - INITIAL.mu) < 0.02 && Math.abs(state.sigma - INITIAL.sigma) < 0.02) return 'wide';
  if (Math.abs(state.mu - MODE_SEEKING_OPT.mu) < 0.02 && Math.abs(state.sigma - MODE_SEEKING_OPT.sigma) < 0.02) return 'mode';
  if (Math.abs(state.mu - MASS_COVERING_OPT.mu) < 0.02 && Math.abs(state.sigma - MASS_COVERING_OPT.sigma) < 0.02) return 'mass';
  return null;
}

export function reduce(state: State, action: Action): State {
  switch (action.type) {
    case 'reset':
      return INITIAL;
    case 'setPreset':
      if (action.preset === 'mode') return { mu: MODE_SEEKING_OPT.mu, sigma: MODE_SEEKING_OPT.sigma };
      if (action.preset === 'mass') return { mu: MASS_COVERING_OPT.mu, sigma: MASS_COVERING_OPT.sigma };
      return INITIAL;
    case 'setMu':
      return Number.isFinite(action.mu) ? { ...state, mu: clamp(action.mu, MU_RANGE) } : state;
    case 'setSigma':
      return Number.isFinite(action.sigma) ? { ...state, sigma: clamp(action.sigma, SIGMA_RANGE) } : state;
  }
}

export function view(state: State) {
  const { z, density: targetDensity } = targetPosteriorGrid();
  const { density: qDensity } = gaussianOnGrid(z, state.mu, state.sigma);
  const metrics = variationalMetrics(state.mu, state.sigma);

  const yMax = Math.max(0.5, ...targetDensity, ...qDensity) * 1.12;

  const paths: PlotPath[] = [
    {
      id: 'target-posterior',
      points: z.map((zi, i) => ({ x: zi, y: targetDensity[i] ?? 0 })),
      series: 0,
      label: 'True bimodal posterior p(z | x)',
    },
    {
      id: 'variational-q',
      points: z.map((zi, i) => ({ x: zi, y: qDensity[i] ?? 0 })),
      series: 1,
      label: `Simple Gaussian q(z) = N(${state.mu.toFixed(2)}, ${state.sigma.toFixed(2)}²)`,
      thin: true,
    },
  ];

  const peakQ = qDensity.reduce((best, cur) => (cur > best ? cur : best), 0);
  const points: PlotPoint[] = [{ x: state.mu, y: peakQ, series: 1, shape: 'diamond' }];

  return {
    metrics,
    gapToEvidence: Math.max(0, metrics.logZ - metrics.elbo),
    yMax,
    paths,
    points,
  };
}
