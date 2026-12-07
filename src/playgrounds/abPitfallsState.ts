// State and view helpers for "A/B testing pitfalls".

import { clamp, type Domain } from '../components/plot/geometry';
import type { PlotLine, PlotPath, PlotPoint } from '../components/plot/Plot2D';
import { multiMetricFalseAlarm, simulateAaPeeking } from '../ml/experiments';

export type PitfallMode = 'peeking' | 'metrics';

export type State = {
  mode: PitfallMode;
  looks: number;
  metrics: number;
  alpha: 0.05 | 0.01;
  seed: number;
};

export type Action =
  | { type: 'reset' }
  | { type: 'setMode'; mode: PitfallMode }
  | { type: 'setLooks'; looks: number }
  | { type: 'setMetrics'; metrics: number }
  | { type: 'setAlpha'; alpha: 0.05 | 0.01 }
  | { type: 'resample' };

export const LOOKS_RANGE: Domain = [1, 20];
export const METRICS_RANGE: Domain = [1, 25];

export const INITIAL: State = {
  mode: 'peeking',
  looks: 10,
  metrics: 10,
  alpha: 0.05,
  seed: 11,
};

export function reduce(state: State, action: Action): State {
  switch (action.type) {
    case 'reset':
      return INITIAL;
    case 'setMode':
      return { ...state, mode: action.mode };
    case 'setLooks':
      return Number.isFinite(action.looks) ? { ...state, looks: Math.round(clamp(action.looks, LOOKS_RANGE)) } : state;
    case 'setMetrics':
      return Number.isFinite(action.metrics) ? { ...state, metrics: Math.round(clamp(action.metrics, METRICS_RANGE)) } : state;
    case 'setAlpha':
      return { ...state, alpha: action.alpha };
    case 'resample':
      return { ...state, seed: state.seed + 1 };
  }
}

export function viewPeeking(state: State) {
  const sim = simulateAaPeeking({
    looks: state.looks,
    experiments: 300,
    usersPerLook: 50,
    baseRate: 0.1,
    alpha: state.alpha,
    seed: state.seed,
  });

  const paths: PlotPath[] = [
    {
      id: 'naive-rate',
      points: sim.lookRates.map((r) => ({ x: r.look, y: r.cumulativeNaive * 100 })),
      series: 1,
      label: 'Naive peeking (p <= α)',
    },
    {
      id: 'seq-rate',
      points: sim.lookRates.map((r) => ({ x: r.look, y: r.cumulativeSequential * 100 })),
      series: 0,
      label: 'Sequential limit (α / looks)',
    },
  ];
  const lines: PlotLine[] = [
    { id: 'nominal-alpha', w: 0, b: state.alpha * 100, style: 'ghost', label: `Advertised α = ${(state.alpha * 100).toFixed(0)}%` },
  ];
  const last = sim.lookRates[sim.lookRates.length - 1];
  const points: PlotPoint[] = [
    { x: last.look, y: last.cumulativeNaive * 100, series: 1, shape: 'diamond' },
    { x: last.look, y: last.cumulativeSequential * 100, series: 0, shape: 'circle' },
  ];

  return {
    sim,
    paths,
    lines,
    points,
    yMax: Math.max(15, Math.ceil(sim.naiveFalseWinRate * 115)),
  };
}

export function viewMetrics(state: State) {
  const res = multiMetricFalseAlarm(state.metrics, state.alpha);
  const curve = Array.from({ length: METRICS_RANGE[1] }, (_, idx) => {
    const m = idx + 1;
    return { x: m, y: multiMetricFalseAlarm(m, state.alpha).anyFalseWinProb * 100 };
  });
  const paths: PlotPath[] = [
    { id: 'family-curve', points: curve, series: 1, label: 'Chance of >= 1 false win (%)' },
  ];
  const points: PlotPoint[] = [
    { x: state.metrics, y: res.anyFalseWinProb * 100, series: 0, shape: 'star', ring: true },
  ];
  return { res, paths, points };
}
