// State and drawing data for the perceptron lesson: the rule played back point by point,
// with the line, the two sides, the numbers of the neuron, and the mistakes of every pass.

import { clipImplicitLine, type Domain } from '../components/plot/geometry';
import type { PlaygroundMessage } from '../components/plot/PlaygroundFrame';
import type { PlotBar, PlotHeatmap, PlotPoint } from '../components/plot/Plot2D';
import { classCount, regionGrid } from '../ml/classData';
import type { Point } from '../ml/linearRegression';
import { MAX_EPOCHS, perceptronOutput, runPerceptron, type PerceptronRun } from '../ml/perceptron';
import { shuffledIndexes } from '../ml/split';
import { INITIAL_DATA, domainsOf, pointsOf, reduceData, type DataAction, type DataState } from './classDataState';

const CLASS_SHAPES = ['circle', 'square', 'triangle', 'diamond'] as const;
export const POINT_CAP = 200;
const SHOW_LAST = 999999;

export type State = {
  data: DataState;
  /** 0 = the points are looked at in the order of the data; any other number = a shuffled order */
  orderSeed: number;
  stepIndex: number;
};

export type Action = { type: 'reset' } | { type: 'data'; action: DataAction } | { type: 'newOrder' } | { type: 'setStepIndex'; i: number };

export const INITIAL: State = { data: { ...INITIAL_DATA, dataset: 'blobs' }, orderSeed: 0, stepIndex: SHOW_LAST };

export function reduce(state: State, action: Action): State {
  switch (action.type) {
    case 'reset':
      return INITIAL;
    case 'data':
      return { ...state, data: reduceData(state.data, action.action, POINT_CAP), stepIndex: SHOW_LAST };
    case 'newOrder':
      return { ...state, orderSeed: state.orderSeed + 1, stepIndex: SHOW_LAST };
    case 'setStepIndex':
      return { ...state, stepIndex: Number.isFinite(action.i) ? Math.max(0, Math.round(action.i)) : state.stepIndex };
  }
}

/** The whole run. `point` in every step is the number of the point in the data, whatever the order was. */
export function computeRun(state: State): PerceptronRun {
  const points = pointsOf(state.data);
  if (classCount(points) !== 2) return { steps: runPerceptron([], { learningRate: 1, epochs: 0 }).steps, mistakesPerEpoch: [], converged: false };
  const order = state.orderSeed === 0 ? points.map((_, i) => i) : shuffledIndexes(points.length, state.orderSeed);
  // From weights of 0 the learning rate only makes every number bigger or smaller: the line is the same. So it is fixed at 1.
  const run = runPerceptron(order.map((i) => points[i]), { learningRate: 1, epochs: MAX_EPOCHS });
  return { ...run, steps: run.steps.map((step) => (step.point < 0 ? step : { ...step, point: order[step.point] })) };
}

export type View = {
  points: PlotPoint[];
  xDomain: Domain;
  yDomain: Domain;
  /** the line where the weighted sum is 0; null while all weights are 0 */
  line: [Point, Point] | null;
  /** which group the neuron answers at every place */
  regions: PlotHeatmap;
  step: number;
  lastStep: number;
  epoch: number;
  stepText: string;
  w: [number, number];
  b: number;
  /** the numbers of the neuron for the point that was looked at in this step, with the weights BEFORE the step */
  current: { x1: number; x2: number; w1: number; w2: number; b: number; sum: number; output: number; answer: number; wasWrong: boolean } | null;
  /** one bar for every finished pass: how many points were wrong */
  mistakeBars: PlotBar[];
  /** mistakes in the pass that is shown, up to this step */
  mistakesSoFar: number;
  hasConverged: boolean;
  message: PlaygroundMessage | null;
};

export function view(state: State, run: PerceptronRun = computeRun(state)): View {
  const data = pointsOf(state.data);
  const { xDomain, yDomain } = domainsOf(state.data);
  const lastStep = run.steps.length - 1;
  const step = Math.min(state.stepIndex, lastStep);
  const shown = run.steps[step];
  const before = run.steps[Math.max(0, step - 1)];
  const looked = shown.point >= 0 ? data[shown.point] : null;
  const groups = classCount(data);

  let stepText = 'Start: all the weights are 0. There is no line yet.';
  if (looked) {
    const where = `Pass ${shown.epoch}, point ${shown.point + 1}`;
    stepText = shown.wasWrong ? `${where}: it is on the wrong side, so the weights change and the line moves.` : `${where}: it is on the right side. Nothing changes.`;
    if (step === lastStep && run.converged) stepText = `Finished: pass ${shown.epoch} was made with no mistake. The line separates the two groups.`;
    else if (step === lastStep) stepText = `Stopped after ${MAX_EPOCHS} passes. The last pass still had ${run.mistakesPerEpoch.at(-1)} mistakes.`;
  }

  let message: PlaygroundMessage | null = null;
  if (groups < 2) message = { tone: 'info', text: 'The perceptron needs examples of two groups.' };
  else if (groups > 2) message = { tone: 'info', text: `The perceptron on this page works with exactly two groups. This data has ${groups} groups.` };
  else if (!run.converged && step === lastStep) {
    message = { tone: 'info', text: `After ${MAX_EPOCHS} passes there are still mistakes: no straight line separates these two groups, so the rule never comes to rest.` };
  }

  const stepsOfEpoch = run.steps.slice(0, step + 1).filter((s) => s.epoch === shown.epoch && s.point >= 0);
  const hasLine = shown.w[0] !== 0 || shown.w[1] !== 0;
  return {
    points: data.map((p, i) => ({ x: p.x, y: p.y, series: p.label, shape: CLASS_SHAPES[p.label], ring: i === shown.point })),
    xDomain,
    yDomain,
    line: hasLine ? clipImplicitLine(shown.w[0], shown.w[1], shown.b, xDomain, yDomain) : null,
    regions: { kind: 'classes', values: regionGrid((p) => (groups === 2 ? perceptronOutput(shown.w, shown.b, p) : -1), xDomain, yDomain) },
    step,
    lastStep,
    epoch: shown.epoch,
    stepText,
    w: shown.w,
    b: shown.b,
    current: looked
      ? {
          x1: looked.x,
          x2: looked.y,
          w1: before.w[0],
          w2: before.w[1],
          b: before.b,
          sum: before.w[0] * looked.x + before.w[1] * looked.y + before.b,
          output: perceptronOutput(before.w, before.b, looked),
          answer: looked.label === 1 ? 1 : 0,
          wasWrong: shown.wasWrong,
        }
      : null,
    mistakeBars: run.mistakesPerEpoch.map((mistakes, i) => ({ x: i + 1, width: 0.7, height: mistakes, series: 1, faint: i + 1 !== shown.epoch })),
    mistakesSoFar: stepsOfEpoch.filter((s) => s.wasWrong).length,
    hasConverged: run.converged,
    message,
  };
}
