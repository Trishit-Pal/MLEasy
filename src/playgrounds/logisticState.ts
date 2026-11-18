// State and drawing data for the logistic regression lesson.
// Part 1: one input (hours studied) and an S-curve that the learner shapes by hand.
// Part 2: two inputs, a model trained by gradient descent, shown as coloured regions and a boundary line.

import { clamp, clipImplicitLine, type Domain } from '../components/plot/geometry';
import type { PlaygroundMessage } from '../components/plot/PlaygroundFrame';
import type { PlotHeatmap, PlotPoint } from '../components/plot/Plot2D';
import passFail from '../data/datasets/pass-fail.json';
import { regionGrid, type Labelled } from '../ml/classData';
import type { Point } from '../ml/linearRegression';
import { fitLogistic, logLoss, probability, runLogistic, sigmoid, type LogisticModel, type LogisticRun } from '../ml/logistic';
import { INITIAL_DATA, classesOf, domainsOf, pointsOf, reduceData, type DataAction, type DataState } from './classDataState';

const CLASS_SHAPES = ['circle', 'square', 'triangle', 'diamond'] as const;

// ---------- Part 1: the S-curve ----------

export const HOURS: { x: number; label: number }[] = passFail;
export const HOURS_DOMAIN: Domain = [0, 10];
export const STEEPNESS_RANGE: Domain = [0.1, 5];
export const THRESHOLD_RANGE: Domain = [0.05, 0.95];
const CURVE_POINTS = 201;
const HOURS_POINTS: Labelled[] = HOURS.map((p) => ({ x: p.x, y: 0, label: p.label }));
const BEST_MODEL = fitLogistic(HOURS_POINTS)!; // the pass/fail data is fixed and not separable, so a best model exists

export type CurveState = {
  /** how fast the chance rises: the weight of the input */
  steepness: number;
  /** the number of hours where the chance is exactly one half */
  middle: number;
  /** a student is called "pass" when the chance is at least this */
  threshold: number;
};

export type CurveAction =
  | { type: 'reset' }
  | { type: 'setSteepness'; steepness: number }
  | { type: 'setMiddle'; middle: number }
  | { type: 'setThreshold'; threshold: number }
  | { type: 'useBest' };

export const CURVE_INITIAL: CurveState = { steepness: 0.5, middle: 3, threshold: 0.5 };

const within = (value: number, range: Domain, fallback: number) => (Number.isFinite(value) ? clamp(value, range) : fallback);

export function reduceCurve(state: CurveState, action: CurveAction): CurveState {
  switch (action.type) {
    case 'reset':
      return CURVE_INITIAL;
    case 'setSteepness':
      return { ...state, steepness: within(action.steepness, STEEPNESS_RANGE, state.steepness) };
    case 'setMiddle':
      return { ...state, middle: within(action.middle, HOURS_DOMAIN, state.middle) };
    case 'setThreshold':
      return { ...state, threshold: within(action.threshold, THRESHOLD_RANGE, state.threshold) };
    case 'useBest':
      return { ...state, steepness: BEST_MODEL.w[0], middle: -BEST_MODEL.b / BEST_MODEL.w[0] };
  }
}

export type CurveView = {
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

export function curveView(state: CurveState): CurveView {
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

// ---------- Part 2: two inputs ----------

export const MAX_STEPS = 500;
export const LEARNING_RATE_RANGE: Domain = [0.01, 10];
export const POINT_CAP = 200;
const SURFACE_GRID = 25;

export type State = {
  data: DataState;
  learningRate: number;
  steps: number;
  /** which step of the training is shown; clamped to the last step */
  stepIndex: number;
  /** a new point that the model is asked about */
  probe: Point;
};

export type Action =
  | { type: 'reset' }
  | { type: 'data'; action: DataAction }
  | { type: 'setLearningRate'; learningRate: number }
  | { type: 'setSteps'; steps: number }
  | { type: 'setStepIndex'; i: number }
  | { type: 'moveProbe'; p: Point };

const centreOf = (data: DataState): Point => {
  const { xDomain, yDomain } = domainsOf(data);
  return { x: (xDomain[0] + xDomain[1]) / 2, y: (yDomain[0] + yDomain[1]) / 2 };
};

export const INITIAL: State = { data: INITIAL_DATA, learningRate: 1, steps: 100, stepIndex: MAX_STEPS, probe: centreOf(INITIAL_DATA) };

export function reduce(state: State, action: Action): State {
  switch (action.type) {
    case 'reset':
      return INITIAL;
    case 'data': {
      const data = reduceData(state.data, action.action, POINT_CAP);
      const isNewData = action.action.type === 'setDataset' || action.action.type === 'setCsv' || action.action.type === 'clearCsv';
      return { ...state, data, stepIndex: MAX_STEPS, probe: isNewData ? centreOf(data) : state.probe };
    }
    case 'setLearningRate':
      return { ...state, learningRate: within(action.learningRate, LEARNING_RATE_RANGE, state.learningRate), stepIndex: MAX_STEPS };
    case 'setSteps':
      return { ...state, steps: Math.round(within(action.steps, [1, MAX_STEPS], state.steps)), stepIndex: MAX_STEPS };
    case 'setStepIndex':
      return { ...state, stepIndex: Number.isFinite(action.i) ? Math.max(0, Math.round(action.i)) : state.stepIndex };
    case 'moveProbe': {
      const { xDomain, yDomain } = domainsOf(state.data);
      return { ...state, probe: { x: clamp(action.p.x, xDomain), y: clamp(action.p.y, yDomain) } };
    }
  }
}

/** The training run for the current data and settings. It does not depend on which step is shown. */
export function computeRun(state: State): LogisticRun | null {
  return runLogistic(pointsOf(state.data), state.learningRate, state.steps);
}

export type View = {
  /** the data points, and last the test point */
  points: PlotPoint[];
  /** how many of `points` are data (the rest is the test point) */
  dataCount: number;
  xDomain: Domain;
  yDomain: Domain;
  model: LogisticModel | null;
  /** class 0 or 1 for every small cell of the graph; null before the first step and without a model */
  regions: PlotHeatmap | null;
  /** the two ends of the line where the chance is exactly one half */
  boundary: [Point, Point] | null;
  step: number;
  lastStep: number;
  loss: number | null;
  /** the loss after every step up to the one shown: x = step, y = loss */
  lossCurve: Point[];
  /** the share of the data points that the model puts in the right group */
  accuracy: number | null;
  /** the chance that the test point belongs to the second group */
  probeChance: number | null;
  /** for the 3D graph: the chance over the whole graph, and every data point at height 0 or 1 */
  surface: { x: number[]; y: number[]; z: number[][]; points: { x: number; y: number; z: number }[] };
  message: PlaygroundMessage | null;
};

const SEPARABLE_TEXT =
  'A straight line separates the two groups perfectly. Then the weights grow at every step, without end: the model only gets more and more sure. Training stops after the chosen number of steps.';

export function view(state: State, run: LogisticRun | null = computeRun(state)): View {
  const data = pointsOf(state.data);
  const { xDomain, yDomain } = domainsOf(state.data);
  const points: PlotPoint[] = [
    ...data.map((p) => ({ x: p.x, y: p.y, series: p.label, shape: CLASS_SHAPES[p.label] })),
    { ...state.probe, series: 3, shape: 'diamond' as const },
  ];

  const along = ([low, high]: Domain) => Array.from({ length: SURFACE_GRID }, (_, i) => low + ((high - low) * i) / (SURFACE_GRID - 1));
  const gridX = along(xDomain);
  const gridY = along(yDomain);
  const surfaceOf = (chance: (p: Point) => number) => ({
    x: gridX,
    y: gridY,
    z: gridY.map((y) => gridX.map((x) => chance({ x, y }))),
    points: data.map((p) => ({ x: p.x, y: p.y, z: p.label === 1 ? 1 : 0 })),
  });
  const common = { points, dataCount: data.length, xDomain, yDomain };

  if (!run) {
    return {
      ...common,
      model: null,
      regions: null,
      boundary: null,
      step: 0,
      lastStep: 0,
      loss: null,
      lossCurve: [],
      accuracy: null,
      probeChance: null,
      surface: surfaceOf(() => 0.5),
      message: { tone: 'info', text: 'The model needs examples of at least two groups.' },
    };
  }

  const lastStep = run.history.length - 1;
  const step = Math.min(state.stepIndex, lastStep);
  const model = run.history[step];
  const chance = (p: Point) => probability(model, p);
  const isUntrained = model.w[0] === 0 && model.w[1] === 0;

  const groups = classesOf(state.data);
  let message: PlaygroundMessage | null = null;
  if (groups > 2 && state.data.csv) {
    message = {
      tone: 'info',
      text: `This file has ${groups} groups. Logistic regression sorts into two: here it separates "${state.data.csv.classNames[1]}" from all the others. The next lesson, softmax regression, handles more groups.`,
    };
  } else if (run.separable) message = { tone: 'info', text: SEPARABLE_TEXT };

  return {
    ...common,
    model,
    regions: isUntrained ? null : { kind: 'classes', values: regionGrid((p) => (chance(p) > 0.5 ? 1 : 0), xDomain, yDomain) },
    boundary: isUntrained ? null : clipImplicitLine(model.w[0], model.w[1], model.b, xDomain, yDomain),
    step,
    lastStep,
    loss: run.losses[step],
    lossCurve: run.losses.slice(0, step + 1).map((loss, i) => ({ x: i, y: loss })),
    accuracy: data.filter((p) => chance(p) > 0.5 === (p.label === 1)).length / data.length,
    probeChance: chance(state.probe),
    surface: surfaceOf(chance),
    message,
  };
}
