// State and drawing data for the logistic regression lesson, part 2: two inputs, a model trained by gradient descent,
// shown as coloured regions and a boundary line. Part 1 (the S-curve) is in sCurveState.ts.

import { clampOr, clipImplicitLine, linspace, type Domain } from '../components/plot/geometry';
import { stepIndexOr } from '../components/plot/playbackTiming';
import type { PlaygroundMessage } from '../components/plot/PlaygroundFrame';
import type { PlotHeatmap, PlotPoint } from '../components/plot/Plot2D';
import { regionGrid } from '../ml/classData';
import type { Point } from '../ml/linearRegression';
import { probability, runLogistic, type LogisticModel, type LogisticRun } from '../ml/logistic';
import { CLASS_SHAPES, INITIAL_DATA, centreOf, classesOf, domainsOf, isNewDataAction, onGraph, pointsOf, reduceData, type DataAction, type DataState } from './classDataState';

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

export const INITIAL: State = { data: INITIAL_DATA, learningRate: 1, steps: 100, stepIndex: MAX_STEPS, probe: centreOf(INITIAL_DATA) };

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

  const gridX = linspace(...xDomain, SURFACE_GRID);
  const gridY = linspace(...yDomain, SURFACE_GRID);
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
