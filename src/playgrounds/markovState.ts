// State and view helpers for "Markov chains and Monte Carlo".

import { clamp, type Domain } from '../components/plot/geometry';
import type { PlotPath, PlotPoint } from '../components/plot/Plot2D';
import { monteCarloPi, stationaryDistribution, stepMarkovChain } from '../ml/experiments';

export type MarkovMode = 'chain' | 'montecarlo';
export type StartState = 0 | 1 | 2;

export type State = {
  mode: MarkovMode;
  startState: StartState;
  step: number;
  dartCount: number;
  seed: number;
};

export type Action =
  | { type: 'reset' }
  | { type: 'setMode'; mode: MarkovMode }
  | { type: 'setStartState'; start: StartState }
  | { type: 'setStep'; step: number }
  | { type: 'setDartCount'; count: number }
  | { type: 'resample' };

export const STATE_NAMES = ['Sunny', 'Cloudy', 'Rainy'] as const;
export const TRANSITION_MATRIX = [
  [0.7, 0.2, 0.1],
  [0.3, 0.4, 0.3],
  [0.2, 0.3, 0.5],
];

export const STEP_RANGE: Domain = [0, 20];
export const DART_RANGE: Domain = [50, 2500];

export const INITIAL: State = {
  mode: 'chain',
  startState: 0,
  step: 5,
  dartCount: 400,
  seed: 42,
};

export function reduce(state: State, action: Action): State {
  switch (action.type) {
    case 'reset':
      return INITIAL;
    case 'setMode':
      return { ...state, mode: action.mode };
    case 'setStartState':
      return { ...state, startState: action.start };
    case 'setStep':
      return Number.isFinite(action.step) ? { ...state, step: Math.round(clamp(action.step, STEP_RANGE)) } : state;
    case 'setDartCount':
      return Number.isFinite(action.count) ? { ...state, dartCount: Math.round(clamp(action.count, DART_RANGE)) } : state;
    case 'resample':
      return { ...state, seed: state.seed + 1 };
  }
}

export function viewChain(state: State) {
  const startVec = [0, 1, 2].map((i) => (i === state.startState ? 1 : 0));
  const history = stepMarkovChain(startVec, TRANSITION_MATRIX, 20);
  const stationary = stationaryDistribution(TRANSITION_MATRIX);
  const current = history[state.step];

  const paths: PlotPath[] = [0, 1, 2].map((col) => ({
    id: `state-${col}`,
    points: history.slice(0, state.step + 1).map((probs, t) => ({ x: t, y: probs[col] })),
    series: col,
    label: STATE_NAMES[col],
  }));
  const points: PlotPoint[] = [0, 1, 2].map((col) => ({
    x: state.step,
    y: current[col],
    series: col,
    shape: col === 0 ? 'circle' : col === 1 ? 'square' : 'diamond',
  }));

  return { current, stationary, paths, points };
}

export function viewMonteCarlo(state: State) {
  const sim = monteCarloPi(state.dartCount, state.seed);
  const quarterCircle = Array.from({ length: 61 }, (_, i) => {
    const x = i / 60;
    return { x, y: Math.sqrt(Math.max(0, 1 - x * x)) };
  });
  const paths: PlotPath[] = [
    { id: 'quarter-circle', points: quarterCircle, series: 2, label: 'x² + y² = 1 arc' },
  ];
  // Cap SVG points at 800 for smooth 60fps interaction while computing estimate across all N darts
  const shown = sim.points.slice(0, 800);
  const points: PlotPoint[] = shown.map((pt) => ({
    x: pt.x,
    y: pt.y,
    series: pt.inside ? 0 : 1,
    shape: pt.inside ? 'circle' : 'cross',
  }));
  return { sim, paths, points };
}
