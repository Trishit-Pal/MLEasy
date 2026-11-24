// State and drawing data for the softmax regression lesson, part 2: a model for three (or 2 to 4) groups, trained by
// gradient descent and shown as coloured regions. Part 1 (from scores to chances) is in scoresState.ts.

import { clampOr, type Domain } from '../components/plot/geometry';
import { stepIndexOr } from '../components/plot/playbackTiming';
import type { PlaygroundMessage } from '../components/plot/PlaygroundFrame';
import type { PlotBar, PlotHeatmap, PlotPoint } from '../components/plot/Plot2D';
import { regionGrid } from '../ml/classData';
import type { Point } from '../ml/linearRegression';
import { classChances, predictClass, runSoftmax, type SoftmaxModel, type SoftmaxRun } from '../ml/softmax';
import { CLASS_SHAPES, INITIAL_DATA, centreOf, classesOf, domainsOf, isNewDataAction, onGraph, pointsOf, reduceData, type DataAction, type DataState } from './classDataState';

const BAR_WIDTH = 0.6;
/** One bar for the chance of every group. */
export const chanceBars = (chances: number[]): PlotBar[] => chances.map((height, k) => ({ x: k, width: BAR_WIDTH, height, series: k }));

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

const THREE_GROUPS: DataState = { ...INITIAL_DATA, dataset: 'three' };
export const INITIAL: State = { data: THREE_GROUPS, learningRate: 1, steps: 100, stepIndex: MAX_STEPS, probe: centreOf(THREE_GROUPS) };

export function reduce(state: State, action: Action): State {
  switch (action.type) {
    case 'reset':
      return INITIAL;
    case 'data': {
      const data = reduceData(state.data, action.action, POINT_CAP);
      const isNewData = isNewDataAction(action.action);
      return { ...state, data, stepIndex: MAX_STEPS, probe: isNewData ? centreOf(data) : state.probe };
    }
    case 'setLearningRate':
      return { ...state, learningRate: clampOr(action.learningRate, LEARNING_RATE_RANGE, state.learningRate), stepIndex: MAX_STEPS };
    case 'setSteps':
      return { ...state, steps: Math.round(clampOr(action.steps, [1, MAX_STEPS], state.steps)), stepIndex: MAX_STEPS };
    case 'setStepIndex':
      return { ...state, stepIndex: stepIndexOr(action.i, state.stepIndex) };
    case 'moveProbe':
      return { ...state, probe: onGraph(state.data, action.p) };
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
