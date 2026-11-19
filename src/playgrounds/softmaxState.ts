// State and drawing data for the softmax regression lesson.
// Part 1: three scores turned into three chances.
// Part 2: a model for three (or 2 to 4) groups, trained by gradient descent and shown as coloured regions.

import { clamp, type Domain } from '../components/plot/geometry';
import type { PlaygroundMessage } from '../components/plot/PlaygroundFrame';
import type { PlotBar, PlotHeatmap, PlotPoint } from '../components/plot/Plot2D';
import { regionGrid } from '../ml/classData';
import type { Point } from '../ml/linearRegression';
import { classChances, predictClass, runSoftmax, softmax, type SoftmaxModel, type SoftmaxRun } from '../ml/softmax';
import { INITIAL_DATA, classesOf, domainsOf, pointsOf, reduceData, type DataAction, type DataState } from './classDataState';

const CLASS_SHAPES = ['circle', 'square', 'triangle', 'diamond'] as const;
const BAR_WIDTH = 0.6;
const chanceBars = (chances: number[]): PlotBar[] => chances.map((height, k) => ({ x: k, width: BAR_WIDTH, height, series: k }));

// ---------- Part 1: from scores to chances ----------

export const SCORE_RANGE: Domain = [-5, 5];
export type ScoresState = { scores: number[] };
export type ScoresAction = { type: 'reset' } | { type: 'setScore'; index: number; value: number };

/** The worked example of the lesson. */
export const SCORES_INITIAL: ScoresState = { scores: [2, 1, 0] };

export function reduceScores(state: ScoresState, action: ScoresAction): ScoresState {
  if (action.type === 'reset') return SCORES_INITIAL;
  const isKnown = Number.isInteger(action.index) && action.index >= 0 && action.index < state.scores.length;
  if (!isKnown || !Number.isFinite(action.value)) return state;
  return { scores: state.scores.map((score, i) => (i === action.index ? clamp(action.value, SCORE_RANGE) : score)) };
}

export type ScoresView = {
  chances: number[];
  /** e to the power of each score: the step between the scores and the chances */
  powers: number[];
  /** the class with the biggest chance */
  winner: number;
  bars: PlotBar[];
};

export function scoresView(state: ScoresState): ScoresView {
  const chances = softmax(state.scores);
  return {
    chances,
    powers: state.scores.map((score) => Math.exp(score)),
    winner: chances.reduce((best, value, k) => (value > chances[best] ? k : best), 0),
    bars: chanceBars(chances),
  };
}

// ---------- Part 2: training on several groups ----------

export const MAX_STEPS = 500;
export const LEARNING_RATE_RANGE: Domain = [0.01, 10];
export const POINT_CAP = 200;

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
const within = (value: number, range: Domain, fallback: number) => (Number.isFinite(value) ? clamp(value, range) : fallback);

const THREE_GROUPS: DataState = { ...INITIAL_DATA, dataset: 'three' };
export const INITIAL: State = { data: THREE_GROUPS, learningRate: 1, steps: 100, stepIndex: MAX_STEPS, probe: centreOf(THREE_GROUPS) };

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
export function computeRun(state: State): SoftmaxRun | null {
  return runSoftmax(pointsOf(state.data), classesOf(state.data), state.learningRate, state.steps);
}

export type View = {
  /** the data points, and last the test point */
  points: PlotPoint[];
  dataCount: number;
  xDomain: Domain;
  yDomain: Domain;
  /** how many groups the model sorts into */
  classes: number;
  model: SoftmaxModel | null;
  /** the class with the highest chance for every small cell of the graph; null before the first step and without a model */
  regions: PlotHeatmap | null;
  step: number;
  lastStep: number;
  loss: number | null;
  lossCurve: Point[];
  accuracy: number | null;
  /** the chance of every class for the test point */
  probeChances: number[] | null;
  probeBars: PlotBar[];
  probeClass: number | null;
  message: PlaygroundMessage | null;
};

export function view(state: State, run: SoftmaxRun | null = computeRun(state)): View {
  const data = pointsOf(state.data);
  const { xDomain, yDomain } = domainsOf(state.data);
  const classes = classesOf(state.data);
  const points: PlotPoint[] = [
    ...data.map((p) => ({ x: p.x, y: p.y, series: p.label, shape: CLASS_SHAPES[p.label] })),
    { ...state.probe, series: 5, shape: 'cross' as const },
  ];
  const common = { points, dataCount: data.length, xDomain, yDomain, classes };

  if (!run) {
    return {
      ...common,
      model: null,
      regions: null,
      step: 0,
      lastStep: 0,
      loss: null,
      lossCurve: [],
      accuracy: null,
      probeChances: null,
      probeBars: [],
      probeClass: null,
      message: { tone: 'info', text: 'The model needs examples of at least two groups.' },
    };
  }

  const lastStep = run.history.length - 1;
  const step = Math.min(state.stepIndex, lastStep);
  const model = run.history[step];
  const isUntrained = model.W.every((w) => w[0] === 0 && w[1] === 0);
  const probeChances = classChances(model, state.probe);

  return {
    ...common,
    model,
    regions: isUntrained ? null : { kind: 'classes', values: regionGrid((p) => predictClass(model, p), xDomain, yDomain) },
    step,
    lastStep,
    loss: run.losses[step],
    lossCurve: run.losses.slice(0, step + 1).map((loss, i) => ({ x: i, y: loss })),
    accuracy: data.filter((p) => predictClass(model, p) === p.label).length / data.length,
    probeChances,
    probeBars: chanceBars(probeChances),
    probeClass: predictClass(model, state.probe),
    message: null,
  };
}
