// State and drawing data for the XGBoost and LightGBM lesson, part 2: the search for the best question with bins.

import type { Domain } from '../components/plot/geometry';
import type { PlotBar } from '../components/plot/Plot2D';
import type { Point } from '../ml/linearRegression';
import { histogramSplits, type SplitCandidate } from '../ml/xgb';
import { TRAIN_POINTS } from './boostingState';
import { WAVY_X_DOMAIN } from './numberTreeState';
import { TRAIN_ANSWERS, inRange } from './xgbState';

export const BINS_RANGE: Domain = [2, 30];
const BINS_LAMBDA = 1;
const BAR_WIDTH = 0.05;
const TRAIN_XS = TRAIN_POINTS.map((p) => p.x);
const START = TRAIN_ANSWERS.reduce((sum, y) => sum + y, 0) / TRAIN_ANSWERS.length;
/** The errors that the first tree is fitted to: answer minus the mean. */
const FIRST_ERRORS = TRAIN_ANSWERS.map((y) => y - START);
const EXACT = histogramSplits(TRAIN_XS, FIRST_ERRORS, TRAIN_XS.length, BINS_LAMBDA);

export type State = { bins: number };
export type Action = { type: 'reset' } | { type: 'setBins'; bins: number };
export const INITIAL: State = { bins: 8 };

export function reduce(state: State, action: Action): State {
  if (action.type === 'reset') return INITIAL;
  return { bins: Math.round(inRange(action.bins, BINS_RANGE, state.bins)) };
}

export type View = {
  xDomain: Domain;
  /** the gain of a question at every gap between two points: what the exact search looks at */
  curve: Point[];
  /** one bar for every place that the search with bins tries; the best one is not faint */
  bars: PlotBar[];
  best: SplitCandidate;
  exactBest: SplitCandidate;
  tried: number;
  exactTried: number;
  gainTop: number;
};

export function view(state: State): View {
  const found = histogramSplits(TRAIN_XS, FIRST_ERRORS, state.bins, BINS_LAMBDA);
  const best = found.best ?? EXACT.best!;
  return {
    xDomain: WAVY_X_DOMAIN,
    curve: EXACT.candidates.map((c) => ({ x: c.threshold, y: Math.max(0, c.gain) })).sort((a, b) => a.x - b.x),
    bars: found.candidates.map((c) => ({ x: c.threshold, width: BAR_WIDTH, height: Math.max(0, c.gain), series: 2, faint: c !== best })),
    best,
    exactBest: EXACT.best!,
    tried: found.candidates.length,
    exactTried: EXACT.candidates.length,
    gainTop: EXACT.best!.gain * 1.1,
  };
}
