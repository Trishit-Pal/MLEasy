// State and view helpers for "Bootstrap and permutation tests".

import { clamp, type Domain } from '../components/plot/geometry';
import type { PlotBar, PlotPath, PlotPoint } from '../components/plot/Plot2D';
import { bootstrapStatistic, exactPermutationTwoSample, permutationTestDiff } from '../ml/inference';

export type ResampleMode = 'bootstrap' | 'permutation';
export type BootStat = 'mean' | 'median';

export type State = {
  mode: ResampleMode;
  stat: BootStat;
  skewed: boolean;
  replicates: number;
  seed: number;
};

export type Action =
  | { type: 'reset' }
  | { type: 'setMode'; mode: ResampleMode }
  | { type: 'setStat'; stat: BootStat }
  | { type: 'toggleSkewed' }
  | { type: 'setReplicates'; replicates: number }
  | { type: 'resample' };

export const BASE_A = [24, 28, 22, 31, 27, 25];
export const BASE_B = [19, 21, 17, 22, 20, 18];
export const REPLICATES_RANGE: Domain = [200, 2000];

export const INITIAL: State = {
  mode: 'bootstrap',
  stat: 'mean',
  skewed: false,
  replicates: 1000,
  seed: 42,
};

export function reduce(state: State, action: Action): State {
  switch (action.type) {
    case 'reset':
      return INITIAL;
    case 'setMode':
      return { ...state, mode: action.mode };
    case 'setStat':
      return { ...state, stat: action.stat };
    case 'toggleSkewed':
      return { ...state, skewed: !state.skewed };
    case 'setReplicates':
      return Number.isFinite(action.replicates)
        ? { ...state, replicates: Math.round(clamp(action.replicates, REPLICATES_RANGE)) }
        : state;
    case 'resample':
      return { ...state, seed: state.seed + 1 };
  }
}

function buildHistogram(values: number[], binCount: number, highlightPredicate?: (center: number) => boolean) {
  const min = Math.min(...values);
  const max = Math.max(...values);
  const pad = Math.max(0.5, (max - min) * 0.08);
  const lo = min - pad;
  const hi = max + pad;
  const width = (hi - lo) / binCount;
  const counts = new Array<number>(binCount).fill(0);
  for (const v of values) {
    const idx = Math.min(binCount - 1, Math.max(0, Math.floor((v - lo) / width)));
    counts[idx] += 1;
  }
  const maxCount = Math.max(1, ...counts);
  const bars: PlotBar[] = counts.map((count, i) => {
    const x = lo + (i + 0.5) * width;
    const isHit = highlightPredicate ? highlightPredicate(x) : false;
    return {
      x,
      width: width * 0.9,
      height: count / maxCount,
      series: isHit ? 1 : 0,
      faint: !isHit && Boolean(highlightPredicate),
    };
  });
  return { bars, xDomain: [lo, hi] as Domain };
}

export function viewBootstrap(state: State) {
  const sample = state.skewed ? [24, 28, 22, 31, 27, 62] : BASE_A;
  const res = bootstrapStatistic(sample, state.stat, state.replicates, state.seed, 0.95)!;
  const { bars, xDomain } = buildHistogram(res.samples, 22);
  const paths: PlotPath[] = [
    { id: 'ci-lo', points: [{ x: res.ciLow, y: 0 }, { x: res.ciLow, y: 1.05 }], series: 1, label: '2.5% / 97.5% CI bounds' },
    { id: 'ci-hi', points: [{ x: res.ciHigh, y: 0 }, { x: res.ciHigh, y: 1.05 }], series: 1, label: '' },
    { id: 'obs', points: [{ x: res.observed, y: 0 }, { x: res.observed, y: 1.05 }], series: 2, label: `Sample ${state.stat} = ${res.observed.toFixed(2)}` },
  ];
  const points: PlotPoint[] = [{ x: res.observed, y: 1.05, series: 2, shape: 'diamond' }];
  return { sample, res, bars, paths, points, xDomain, yDomain: [0, 1.15] as Domain };
}

let cachedExactPerm: ReturnType<typeof exactPermutationTwoSample> | null = null;

export function viewPermutation(state: State) {
  const res = permutationTestDiff(BASE_A, BASE_B, state.replicates, state.seed)!;
  if (!cachedExactPerm) cachedExactPerm = exactPermutationTwoSample(BASE_A, BASE_B);
  const exact = cachedExactPerm!;
  const absObs = Math.abs(res.observedDiff);
  const { bars, xDomain } = buildHistogram(res.nullDiffs, 22, (center) => Math.abs(center) >= absObs);
  const fullDomain: Domain = [Math.min(xDomain[0], -absObs - 0.8), Math.max(xDomain[1], absObs + 0.8)];
  const paths: PlotPath[] = [
    { id: 'obs-pos', points: [{ x: absObs, y: 0 }, { x: absObs, y: 1.05 }], series: 1, label: `Observed ±${absObs.toFixed(2)}` },
    { id: 'obs-neg', points: [{ x: -absObs, y: 0 }, { x: -absObs, y: 1.05 }], series: 1, label: '' },
  ];
  return { res, exact, bars, paths, xDomain: fullDomain, yDomain: [0, 1.15] as Domain };
}
