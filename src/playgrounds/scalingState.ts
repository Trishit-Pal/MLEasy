// State and drawing data for the feature scaling playground.
// The same data and the same model are used three times: with the raw numbers,
// with min-max scaling, and with standard scaling. Only the scaling changes.

import { paddedDomain, type Domain } from '../components/plot/geometry';
import type { PlotHeatmap } from '../components/plot/Plot2D';
import rows from '../data/datasets/age-salary.json';
import type { Point } from '../ml/linearRegression';
import { DEFAULT_HYPER, runOptimizer } from '../ml/optimizers';
import { minMaxScale, standardScale } from '../ml/scaling';
import { twoInputProblem } from '../ml/twoInputRegression';

/** 40 people: age in years, salary in rupees a month, and money spent on travel (the answer to predict). */
export const AGE: number[] = rows.map((r) => r.age);
export const SALARY: number[] = rows.map((r) => r.salary);
export const SPEND: number[] = rows.map((r) => r.spend);

export type ScalingMode = 'none' | 'minmax' | 'standard';
export const MODE_LABELS: Record<ScalingMode, string> = {
  none: 'No scaling (the raw numbers)',
  minmax: 'Min-max scaling (every input from 0 to 1)',
  standard: 'Standard scaling (mean 0, spread 1)',
};

export type State = { mode: ScalingMode; steps: number; stepIndex: number };
export type Action =
  | { type: 'reset' }
  | { type: 'setMode'; mode: ScalingMode }
  | { type: 'setSteps'; steps: number }
  | { type: 'setStepIndex'; i: number };

export const INITIAL: State = { mode: 'none', steps: 100, stepIndex: 100 };

export function reduce(state: State, action: Action): State {
  switch (action.type) {
    case 'reset':
      return INITIAL;
    case 'setMode':
      return { ...state, mode: action.mode, stepIndex: state.steps };
    case 'setSteps':
      return { ...state, steps: action.steps, stepIndex: action.steps };
    case 'setStepIndex':
      return { ...state, stepIndex: Math.min(state.steps, Math.max(0, action.i)) };
  }
}

const SCALERS: Record<ScalingMode, (values: number[]) => number[]> = {
  none: (values) => values,
  minmax: minMaxScale,
  standard: standardScale,
};

const MAP_COLUMNS = 120;
const MAP_ROWS = 80;
/** "Arrived" = within this share of the drop from the starting loss to the best loss. */
const NEAR_BEST_SHARE = 0.01;

export type FeatureRow = { name: string; min: number; max: number };

export type View = {
  /** the people as points: x = age, y = salary, after the chosen scaling */
  points: Point[];
  xDomain: Domain;
  yDomain: Domain;
  features: FeatureRow[];
  /** how many times steeper the loss surface is in its steepest direction than in its flattest */
  steepnessRatio: number;
  /** the largest learning rate that is still safe for this surface; gradient descent uses it */
  learningRate: number;
  /** the walk of gradient descent on the map of weights, up to the shown step */
  path: Point[];
  lastStep: number;
  stepIndex: number;
  lossNow: number;
  bestLoss: number;
  reached: boolean;
  best: Point;
  map: PlotHeatmap;
  wDomain: Domain;
  w2Domain: Domain;
};

/** A range that holds 0 (the start), the best weight and every weight the walk visits, with some room on both sides. */
function weightRange(best: number, visited: number[]): Domain {
  const low = Math.min(0, best, ...visited);
  const high = Math.max(0, best, ...visited);
  const pad = (high - low) * 0.3 || 1;
  return [low - pad, high + pad];
}

export type ScalingRun = {
  points: View['points'];
  xDomain: Domain;
  yDomain: Domain;
  features: View['features'];
  steepnessRatio: number;
  learningRate: number;
  fullPath: View['path'];
  values: number[];
  bestLoss: number;
  best: View['best'];
  map: View['map'];
  wDomain: Domain;
  w2Domain: Domain;
};

export function computeScalingRun(mode: ScalingMode, steps: number): ScalingRun {
  const scale = SCALERS[mode];
  const age = scale(AGE);
  const salary = scale(SALARY);
  const problem = twoInputProblem(age, salary, SPEND);

  const learningRate = 1 / problem.steepest;
  const run = runOptimizer('gd', problem.grad, problem.f, { x: 0, y: 0 }, { ...DEFAULT_HYPER, learningRate }, steps);

  // the whole run decides the axes (not only the steps shown so far), so the map does not jump during playback
  const wDomain = weightRange(problem.best.x, run.path.map((p) => p.x));
  const w2Domain = weightRange(problem.best.y, run.path.map((p) => p.y));
  const values = Array.from({ length: MAP_ROWS }, (_, row) =>
    Array.from({ length: MAP_COLUMNS }, (_, column) =>
      problem.f({
        x: wDomain[0] + ((wDomain[1] - wDomain[0]) * column) / (MAP_COLUMNS - 1),
        y: w2Domain[0] + ((w2Domain[1] - w2Domain[0]) * row) / (MAP_ROWS - 1),
      }),
    ),
  );

  return {
    points: age.map((x, i) => ({ x, y: salary[i] })),
    xDomain: paddedDomain(age),
    yDomain: paddedDomain(salary),
    features: [
      { name: 'Age', min: Math.min(...age), max: Math.max(...age) },
      { name: 'Salary', min: Math.min(...salary), max: Math.max(...salary) },
    ],
    steepnessRatio: problem.steepest / problem.flattest,
    learningRate,
    fullPath: run.path,
    values: run.values,
    bestLoss: problem.bestLoss,
    best: problem.best,
    map: { values, scale: 'log' },
    wDomain,
    w2Domain,
  };
}

export function view(state: State, precomputed?: ScalingRun): View {
  const base = precomputed ?? computeScalingRun(state.mode, state.steps);
  const lastStep = base.fullPath.length - 1;
  const stepIndex = Math.min(state.stepIndex, lastStep);
  const lossNow = base.values[stepIndex]!;
  const startLoss = base.values[0]!;

  return {
    points: base.points,
    xDomain: base.xDomain,
    yDomain: base.yDomain,
    features: base.features,
    steepnessRatio: base.steepnessRatio,
    learningRate: base.learningRate,
    path: base.fullPath.slice(0, stepIndex + 1),
    lastStep,
    stepIndex,
    lossNow,
    bestLoss: base.bestLoss,
    reached: lossNow <= base.bestLoss + NEAR_BEST_SHARE * (startLoss - base.bestLoss),
    best: base.best,
    map: base.map,
    wDomain: base.wDomain,
    w2Domain: base.w2Domain,
  };
}
