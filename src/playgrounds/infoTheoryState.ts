// State and view calculation for "Information theory: entropy, KL, mutual information and MaxEnt".

import { clamp, type Domain } from '../components/plot/geometry';
import type { PlotBar, PlotPath, PlotPoint } from '../components/plot/Plot2D';
import {
  binnedMutualInformation,
  generateMiDataset,
  klDivergence,
  maxEntropyUniform,
  maxEntropyWithMean,
  pearsonR,
  shannonEntropy,
  type MiDatasetKind,
} from '../ml/advanced';

export type InfoMode = 'kl' | 'mi';
export type InfoPreset = 'skewed' | 'uniform' | 'tilted';

export type State = {
  mode: InfoMode;
  preset: InfoPreset;
  pWeights: [number, number, number, number];
  qUniformBias: number;
  miKind: MiDatasetKind;
  noise: number;
};

export type Action =
  | { type: 'reset' }
  | { type: 'setMode'; mode: InfoMode }
  | { type: 'setPreset'; preset: InfoPreset }
  | { type: 'setPWeight'; index: 0 | 1 | 2 | 3; value: number }
  | { type: 'setQBias'; value: number }
  | { type: 'setMiKind'; kind: MiDatasetKind }
  | { type: 'setNoise'; noise: number };

export const WEIGHT_RANGE: Domain = [0, 100];
export const Q_BIAS_RANGE: Domain = [0, 1];
export const NOISE_RANGE: Domain = [0.02, 0.4];

export const INITIAL: State = {
  mode: 'kl',
  preset: 'skewed',
  pWeights: [50, 25, 15, 10],
  qUniformBias: 1,
  miKind: 'u-curve',
  noise: 0.08,
};

function normalizeFour(raw: readonly [number, number, number, number]): [number, number, number, number] {
  const clean = raw.map((w) => (Number.isFinite(w) && w > 0 ? w : 0));
  const sum = clean.reduce((a, b) => a + b, 0);
  if (!(sum > 0)) return [0.25, 0.25, 0.25, 0.25];
  return [clean[0] / sum, clean[1] / sum, clean[2] / sum, clean[3] / sum];
}

export function reduce(state: State, action: Action): State {
  switch (action.type) {
    case 'reset':
      return INITIAL;
    case 'setMode':
      return state.mode === action.mode ? state : { ...state, mode: action.mode };
    case 'setPreset': {
      if (action.preset === 'uniform') {
        return { ...state, preset: 'uniform', pWeights: [25, 25, 25, 25] };
      }
      if (action.preset === 'tilted') {
        const tilted = maxEntropyWithMean(4, 2.0).map((v) => Math.round(v * 100));
        return {
          ...state,
          preset: 'tilted',
          pWeights: [tilted[0] ?? 12, tilted[1] ?? 18, tilted[2] ?? 28, tilted[3] ?? 42],
        };
      }
      return { ...state, preset: 'skewed', pWeights: [50, 25, 15, 10] };
    }
    case 'setPWeight': {
      if (!Number.isFinite(action.value)) return state;
      const clamped = Math.round(clamp(action.value, WEIGHT_RANGE));
      const next: [number, number, number, number] = [...state.pWeights];
      next[action.index] = clamped;
      return { ...state, pWeights: next };
    }
    case 'setQBias':
      return Number.isFinite(action.value)
        ? { ...state, qUniformBias: clamp(action.value, Q_BIAS_RANGE) }
        : state;
    case 'setMiKind':
      return state.miKind === action.kind ? state : { ...state, miKind: action.kind };
    case 'setNoise':
      return Number.isFinite(action.noise) ? { ...state, noise: clamp(action.noise, NOISE_RANGE) } : state;
  }
}

export function viewKl(state: State) {
  const p = normalizeFour(state.pWeights);
  const uni = maxEntropyUniform(4);
  const qSkewed: [number, number, number, number] = [0.5, 0.25, 0.15, 0.1];
  const blend = state.qUniformBias;
  const q: [number, number, number, number] = [
    blend * uni[0] + (1 - blend) * qSkewed[0],
    blend * uni[1] + (1 - blend) * qSkewed[1],
    blend * uni[2] + (1 - blend) * qSkewed[2],
    blend * uni[3] + (1 - blend) * qSkewed[3],
  ];

  const entropyP = shannonEntropy(p, 2);
  const maxEntropy = 2;
  const klPQ = klDivergence(p, q, 2);
  const klQP = klDivergence(q, p, 2);

  const bars: PlotBar[] = [];
  for (let i = 0; i < 4; i++) {
    const center = i + 1;
    bars.push({ x: center - 0.16, width: 0.28, height: p[i], series: 0 });
    bars.push({ x: center + 0.16, width: 0.28, height: q[i], series: 1, faint: true });
  }

  const paths: PlotPath[] = [
    {
      id: 'uniform-cap',
      points: [
        { x: 0.5, y: 0.25 },
        { x: 4.5, y: 0.25 },
      ],
      series: 2,
      label: 'Uniform MaxEnt level (0.25 each)',
      thin: true,
    },
  ];

  return { p, q, entropyP, maxEntropy, klPQ, klQP, bars, paths };
}

export function viewMi(state: State) {
  const { xs, ys } = generateMiDataset(state.miKind, state.noise, 120, 42);
  const r = pearsonR(xs, ys);
  const mi = binnedMutualInformation(xs, ys, 6, 2);

  const points: PlotPoint[] = xs.map((x, idx) => ({
    x,
    y: ys[idx] ?? 0,
    series: 0,
    shape: 'circle',
  }));

  const minY = Math.min(-1.2, ...ys) - 0.2;
  const maxY = Math.max(1.2, ...ys) + 0.2;

  return { r, mi, points, yDomain: [minY, maxY] as Domain };
}
