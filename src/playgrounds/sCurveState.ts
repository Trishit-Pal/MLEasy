// State and drawing data for the logistic regression lesson, part 1: one input (hours studied) and an S-curve that the
// learner shapes by hand.

import { clampOr, type Domain } from '../components/plot/geometry';
import type { PlotPoint } from '../components/plot/Plot2D';
import passFail from '../data/datasets/pass-fail.json';
import type { Labelled } from '../ml/classData';
import type { Point } from '../ml/linearRegression';
import { fitLogistic, logLoss, sigmoid, type LogisticModel } from '../ml/logistic';
import { CLASS_SHAPES } from './classDataState';

export const HOURS: { x: number; label: number }[] = passFail;
export const HOURS_DOMAIN: Domain = [0, 10];
export const STEEPNESS_RANGE: Domain = [0.1, 5];
export const THRESHOLD_RANGE: Domain = [0.05, 0.95];
const CURVE_POINTS = 201;
const HOURS_POINTS: Labelled[] = HOURS.map((p) => ({ x: p.x, y: 0, label: p.label }));
const BEST_MODEL = fitLogistic(HOURS_POINTS)!; // the pass/fail data is fixed and not separable, so a best model exists

export type State = {
  /** how fast the chance rises: the weight of the input */
  steepness: number;
  /** the number of hours where the chance is exactly one half */
  middle: number;
  /** a student is called "pass" when the chance is at least this */
  threshold: number;
};

export type Action =
  | { type: 'reset' }
  | { type: 'setSteepness'; steepness: number }
  | { type: 'setMiddle'; middle: number }
  | { type: 'setThreshold'; threshold: number }
  | { type: 'useBest' };

export const INITIAL: State = { steepness: 0.5, middle: 3, threshold: 0.5 };

export function reduce(state: State, action: Action): State {
  switch (action.type) {
    case 'reset':
      return INITIAL;
    case 'setSteepness':
      return { ...state, steepness: clampOr(action.steepness, STEEPNESS_RANGE, state.steepness) };
    case 'setMiddle':
      return { ...state, middle: clampOr(action.middle, HOURS_DOMAIN, state.middle) };
    case 'setThreshold':
      return { ...state, threshold: clampOr(action.threshold, THRESHOLD_RANGE, state.threshold) };
    case 'useBest':
      return { ...state, steepness: BEST_MODEL.w[0], middle: -BEST_MODEL.b / BEST_MODEL.w[0] };
  }
}

export type View = {
  /** every student: x = hours, y = 0 (failed) or 1 (passed) */
  points: PlotPoint[];
  /** the chance to pass for every number of hours */
  curve: Point[];
  loss: number;
  bestLoss: number;
  /** where the curve crosses the threshold; null when that is outside the graph */
  cutX: number | null;
  counts: { rightPass: number; wrongPass: number; rightFail: number; wrongFail: number };
  accuracy: number;
};

export function view(state: State): View {
  const model: LogisticModel = { w: [state.steepness, 0], b: -state.steepness * state.middle };
  const chance = (hours: number) => sigmoid(state.steepness * (hours - state.middle));

  // chance = threshold  <=>  steepness × (hours − middle) = ln(threshold / (1 − threshold))
  const cut = state.middle + Math.log(state.threshold / (1 - state.threshold)) / state.steepness;
  const counts = { rightPass: 0, wrongPass: 0, rightFail: 0, wrongFail: 0 };
  for (const student of HOURS) {
    const isCalledPass = chance(student.x) >= state.threshold;
    if (isCalledPass) counts[student.label === 1 ? 'rightPass' : 'wrongPass']++;
    else counts[student.label === 1 ? 'wrongFail' : 'rightFail']++;
  }

  return {
    points: HOURS.map((p) => ({ x: p.x, y: p.label, series: p.label, shape: CLASS_SHAPES[p.label] })),
    curve: Array.from({ length: CURVE_POINTS }, (_, i) => {
      const x = HOURS_DOMAIN[0] + ((HOURS_DOMAIN[1] - HOURS_DOMAIN[0]) * i) / (CURVE_POINTS - 1);
      return { x, y: chance(x) };
    }),
    loss: logLoss(HOURS_POINTS, model),
    bestLoss: logLoss(HOURS_POINTS, BEST_MODEL),
    cutX: cut >= HOURS_DOMAIN[0] && cut <= HOURS_DOMAIN[1] ? cut : null,
    counts,
    accuracy: (counts.rightPass + counts.rightFail) / HOURS.length,
  };
}
