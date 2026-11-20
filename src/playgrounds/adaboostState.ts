// State and drawing data for the AdaBoost lesson: the rounds played back one by one,
// with the weight of every point, the newest stump, and the regions of all the stumps so far.

import { clamp, type Domain } from '../components/plot/geometry';
import type { PlaygroundMessage } from '../components/plot/PlaygroundFrame';
import type { PlotBar, PlotHeatmap, PlotPoint } from '../components/plot/Plot2D';
import { adaBoostPredict, runAdaBoost, type BoostRun } from '../ml/adaboost';
import { classCount, regionGrid } from '../ml/classData';
import type { Point } from '../ml/linearRegression';
import { INITIAL_DATA, domainsOf, pointsOf, reduceData, type DataAction, type DataState } from './classDataState';

const CLASS_SHAPES = ['circle', 'square', 'triangle', 'diamond'] as const;
export const ROUNDS_RANGE: Domain = [1, 50];
export const POINT_CAP = 200;
const SHOW_LAST = 9999;

export type State = {
  data: DataState;
  /** how many rounds (stumps) are run at most */
  rounds: number;
  /** how many of the rounds are shown; clamped to the rounds that were really run */
  stepIndex: number;
};

export type Action =
  | { type: 'reset' }
  | { type: 'data'; action: DataAction }
  | { type: 'setRounds'; rounds: number }
  | { type: 'setStepIndex'; i: number };

const MOONS: DataState = { ...INITIAL_DATA, dataset: 'moons' };
export const INITIAL: State = { data: MOONS, rounds: 10, stepIndex: SHOW_LAST };

export function reduce(state: State, action: Action): State {
  switch (action.type) {
    case 'reset':
      return INITIAL;
    case 'data':
      return { ...state, data: reduceData(state.data, action.action, POINT_CAP), stepIndex: SHOW_LAST };
    case 'setRounds':
      return { ...state, rounds: Number.isFinite(action.rounds) ? Math.round(clamp(action.rounds, ROUNDS_RANGE)) : state.rounds, stepIndex: SHOW_LAST };
    case 'setStepIndex':
      return { ...state, stepIndex: Number.isFinite(action.i) ? Math.max(0, Math.round(action.i)) : state.stepIndex };
  }
}

/** All the rounds for the current data. It does not depend on which round is shown. */
export function computeRun(state: State): BoostRun {
  const points = pointsOf(state.data);
  // the method on this page is the two-group AdaBoost; with more groups there is no model (the page says why)
  if (classCount(points) > 2) return { stages: [], stoppedBecause: 'rounds' };
  return runAdaBoost(points, state.rounds);
}

export type RoundRow = { round: number; feature: 0 | 1; threshold: number; error: number; alpha: number };

export type View = {
  /** the data points; a point that is heavier now than at the start carries a ring */
  points: PlotPoint[];
  xDomain: Domain;
  yDomain: Domain;
  /** how many rounds are shown (0 = before the first round) and how many were run */
  step: number;
  lastStep: number;
  /** the weight of every point after the shown round: x = number of the point, height = weight */
  weightBars: PlotBar[];
  /** the highest weight, for the axis of the bar graph */
  weightTop: number;
  /** the regions of the stumps so far, by their weighted vote; null before the first round */
  regions: PlotHeatmap | null;
  /** the line of the stump of the shown round */
  stumpLine: [Point, Point] | null;
  /** one row for every round up to the shown one */
  rows: RoundRow[];
  /** after every round: the share of the training points that the model so far gets wrong */
  errorCurve: Point[];
  trainAccuracy: number | null;
  message: PlaygroundMessage | null;
};

export function view(state: State, run: BoostRun = computeRun(state)): View {
  const data = pointsOf(state.data);
  const { xDomain, yDomain } = domainsOf(state.data);
  const lastStep = run.stages.length;
  const step = Math.min(state.stepIndex, lastStep);
  const start = data.length > 0 ? 1 / data.length : 0;
  const weights = step === 0 ? data.map(() => start) : run.stages[step - 1].weights;
  const groupOf = (label: number) => (label === 1 ? 1 : 0);
  const wrongShare = (upTo: number) => data.filter((p) => adaBoostPredict(run.stages, p, upTo) !== groupOf(p.label)).length / Math.max(1, data.length);

  const newest = step > 0 ? run.stages[step - 1] : null;
  let stumpLine: [Point, Point] | null = null;
  if (newest && Number.isFinite(newest.threshold)) {
    stumpLine =
      newest.feature === 0
        ? [{ x: newest.threshold, y: yDomain[0] }, { x: newest.threshold, y: yDomain[1] }]
        : [{ x: xDomain[0], y: newest.threshold }, { x: xDomain[1], y: newest.threshold }];
  }

  let message: PlaygroundMessage | null = null;
  if (classCount(data) < 2) message = { tone: 'info', text: 'The model needs examples of at least two groups.' };
  else if (classCount(data) > 2) message = { tone: 'info', text: `AdaBoost on this page works with exactly two groups. This data has ${classCount(data)} groups.` };
  else if (run.stoppedBecause === 'perfect') {
    message = { tone: 'info', text: `The stump of round ${lastStep} made no mistake on the weighted points, so boosting stopped: nothing is left to repair.` };
  } else if (run.stoppedBecause === 'no-better-than-chance') {
    message = { tone: 'info', text: `After ${lastStep} ${lastStep === 1 ? 'round' : 'rounds'} no single question was better than guessing on the weighted points, so boosting stopped.` };
  }

  return {
    points: data.map((p, i) => ({ x: p.x, y: p.y, series: p.label, shape: CLASS_SHAPES[p.label], ring: weights[i] > start * (1 + 1e-9) })),
    xDomain,
    yDomain,
    step,
    lastStep,
    weightBars: weights.map((height, i) => ({ x: i + 1, width: 0.8, height, series: data[i].label })),
    weightTop: Math.max(start, ...weights),
    regions: step === 0 ? null : { kind: 'classes', values: regionGrid((p) => adaBoostPredict(run.stages, p, step), xDomain, yDomain) },
    stumpLine,
    rows: run.stages.slice(0, step).map((stage, i) => ({ round: i + 1, feature: stage.feature, threshold: stage.threshold, error: stage.error, alpha: stage.alpha })),
    errorCurve: run.stages.map((_, i) => ({ x: i + 1, y: wrongShare(i + 1) })),
    trainAccuracy: step === 0 ? null : 1 - wrongShare(step),
    message,
  };
}
