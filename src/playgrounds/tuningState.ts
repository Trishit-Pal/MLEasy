// State and drawing data for the hyperparameter tuning playground.
// The model is a curve with two hyperparameters: its degree, and the strength of a "ridge" penalty
// that keeps the curve smooth. Each pair of settings is judged by its loss on the validation points.

import type { Domain } from '../components/plot/geometry';
import type { PlotHeatmap } from '../components/plot/Plot2D';
import wavy from '../data/datasets/wavy.json';
import type { Point } from '../ml/linearRegression';
import { polyFit, polyLoss } from '../ml/polynomial';
import { mulberry32 } from '../ml/rng';

/** The 40 wave points, cut into three groups. */
export const TRAIN: Point[] = wavy.slice(0, 20); // the model learns from these
export const VALIDATION: Point[] = wavy.slice(20, 30); // used to choose the settings
export const TEST: Point[] = wavy.slice(30); // used once at the end, to judge the chosen model

export const DEGREE_RANGE: [number, number] = [1, 12];
/** The ridge strength is searched on a log scale: -4 means 0.0001 and 3 means 1000. */
export const LOG_RIDGE_RANGE: [number, number] = [-4, 3];
const MAP_ROW_STEP = 0.25;
const MAP_ROWS = (LOG_RIDGE_RANGE[1] - LOG_RIDGE_RANGE[0]) / MAP_ROW_STEP + 1;
/** Axis ranges that put every cell of the map exactly around its own degree and ridge strength. */
export const MAP_X_DOMAIN: Domain = [DEGREE_RANGE[0] - 0.5, DEGREE_RANGE[1] + 0.5];
export const MAP_Y_DOMAIN: Domain = [LOG_RIDGE_RANGE[0] - MAP_ROW_STEP / 2, LOG_RIDGE_RANGE[1] + MAP_ROW_STEP / 2];

export type State = { perAxis: number; seed: number };
export type Action = { type: 'reset' } | { type: 'setPerAxis'; perAxis: number } | { type: 'newRandom' };

export const INITIAL: State = { perAxis: 3, seed: 1 };

export function reduce(state: State, action: Action): State {
  switch (action.type) {
    case 'reset':
      return INITIAL;
    case 'setPerAxis':
      return { ...state, perAxis: Math.min(6, Math.max(2, Math.round(action.perAxis))) };
    case 'newRandom':
      return { ...state, seed: state.seed + 1 };
  }
}

function fit(degree: number, logRidge: number) {
  return polyFit(TRAIN, degree, 10 ** logRidge)!;
}

/** Train with these settings on the training points, then measure the loss on the validation points. */
export function validationLoss(degree: number, logRidge: number): number {
  return polyLoss(fit(degree, logRidge), VALIDATION);
}

let cachedMap: PlotHeatmap | null = null;
/** The validation loss for every degree (columns) and many ridge strengths (rows, weakest at the bottom). */
export function lossMap(): PlotHeatmap {
  if (!cachedMap) {
    const values = Array.from({ length: MAP_ROWS }, (_, row) =>
      Array.from({ length: DEGREE_RANGE[1] - DEGREE_RANGE[0] + 1 }, (_, column) =>
        validationLoss(DEGREE_RANGE[0] + column, LOG_RIDGE_RANGE[0] + row * MAP_ROW_STEP),
      ),
    );
    cachedMap = { values, scale: 'log', bands: 16 };
  }
  return cachedMap;
}

export type Try = { degree: number; logRidge: number; loss: number };
export type Search = {
  tries: Try[];
  /** the try with the smallest validation loss */
  best: Try;
  /** the loss of that chosen model on the test points, which were never used for choosing */
  testLoss: number;
};

function evenly(from: number, to: number, count: number): number[] {
  return Array.from({ length: count }, (_, i) => from + ((to - from) * i) / (count - 1));
}

function judge(candidates: { degree: number; logRidge: number }[]): Search {
  const tries = candidates.map((c) => ({ ...c, loss: validationLoss(c.degree, c.logRidge) }));
  const best = tries.reduce((winner, t) => (t.loss < winner.loss ? t : winner));
  return { tries, best, testLoss: polyLoss(fit(best.degree, best.logRidge), TEST) };
}

export type View = { grid: Search; random: Search };

export function view(state: State): View {
  // Grid search: a few evenly spaced values of each setting, and every combination of them.
  const degrees = evenly(DEGREE_RANGE[0], DEGREE_RANGE[1], state.perAxis).map(Math.round);
  const ridges = evenly(LOG_RIDGE_RANGE[0], LOG_RIDGE_RANGE[1], state.perAxis);
  const gridCandidates = ridges.flatMap((logRidge) => degrees.map((degree) => ({ degree, logRidge })));

  // Random search: the same number of tries, each at a random place in the same area.
  const rand = mulberry32(state.seed);
  const degreeCount = DEGREE_RANGE[1] - DEGREE_RANGE[0] + 1;
  const randomCandidates = Array.from({ length: gridCandidates.length }, () => ({
    degree: DEGREE_RANGE[0] + Math.floor(rand() * degreeCount),
    logRidge: LOG_RIDGE_RANGE[0] + (LOG_RIDGE_RANGE[1] - LOG_RIDGE_RANGE[0]) * rand(),
  }));

  return { grid: judge(gridCandidates), random: judge(randomCandidates) };
}
