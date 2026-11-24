// State and drawing data for the metrics lesson, part 1: a model that predicts a number, measured in four ways.
// Part 2 (a model that says yes or no) is in classificationMetricsState.ts.

import { HOURS_SCORE } from '../ml/datasets';
import { fitExact, type Line, type Point } from '../ml/linearRegression';
import { mae, meanSquaredError, r2, rmse } from '../ml/metrics';

export type State = Line & { points: Point[] };
export type Action =
  | { type: 'reset' }
  | { type: 'setW'; w: number }
  | { type: 'setB'; b: number }
  | { type: 'useBest' }
  | { type: 'movePoint'; index: number; p: Point };

/** A line that is clearly not the best one, so there are errors to measure. */
export const INITIAL: State = { w: 5, b: 20, points: HOURS_SCORE };

export function reduce(state: State, action: Action): State {
  switch (action.type) {
    case 'reset':
      return INITIAL;
    case 'setW':
      return { ...state, w: action.w };
    case 'setB':
      return { ...state, b: action.b };
    case 'useBest': {
      const best = fitExact(state.points);
      return best ? { ...state, ...best } : state;
    }
    case 'movePoint':
      return { ...state, points: state.points.map((p, i) => (i === action.index ? action.p : p)) };
  }
}

export type View = { mae: number | null; mse: number | null; rmse: number | null; r2: number | null };

export function view(state: State): View {
  const yTrue = state.points.map((p) => p.y);
  const yPred = state.points.map((p) => state.w * p.x + state.b);
  return { mae: mae(yTrue, yPred), mse: meanSquaredError(yTrue, yPred), rmse: rmse(yTrue, yPred), r2: r2(yTrue, yPred) };
}
