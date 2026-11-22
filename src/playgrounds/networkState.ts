// State and drawing data for the lesson on networks of several layers.
// Part 1: a small network trained on two groups, played back step by step.
// Part 2: the activation functions and their slopes in one graph.

import { clamp, type Domain } from '../components/plot/geometry';
import type { PlaygroundMessage } from '../components/plot/PlaygroundFrame';
import type { PlotHeatmap, PlotPath, PlotPoint } from '../components/plot/Plot2D';
import { classCount, regionGrid } from '../ml/classData';
import type { Point } from '../ml/linearRegression';
import { activate, createNetwork, deadShare, predictChance, slopeOf, trainNetwork, type Activation, type Network, type TrainingFrame } from '../ml/mlp';
import { INITIAL_DATA, domainsOf, pointsOf, reduceData, type DataAction, type DataState } from './classDataState';

const CLASS_SHAPES = ['circle', 'square', 'triangle', 'diamond'] as const;
export const POINT_CAP = 200;
export const LAYER_RANGE: Domain = [1, 2];
export const NEURON_RANGE: Domain = [1, 8];
export const LEARNING_RATE_RANGE: Domain = [0.05, 3];
export const STEP_RANGE: Domain = [100, 2000];
/** The playback has this many frames after the start, whatever the number of steps. */
export const FRAMES = 100;
export const SURFACE_GRID = 41;
const SHOW_LAST = 999999;

/** 'identity' = no activation function at all: the neurons send on their sums unchanged. */
export type HiddenChoice = 'tanh' | 'relu' | 'sigmoid' | 'identity';

export type State = {
  data: DataState;
  /** hidden layers, and neurons in each of them */
  layers: number;
  neurons: number;
  activation: HiddenChoice;
  learningRate: number;
  steps: number;
  /** changes the random starting weights */
  seed: number;
  stepIndex: number;
};

export type Action =
  | { type: 'reset' }
  | { type: 'data'; action: DataAction }
  | { type: 'setLayers'; layers: number }
  | { type: 'setNeurons'; neurons: number }
  | { type: 'setActivation'; activation: HiddenChoice }
  | { type: 'setLearningRate'; learningRate: number }
  | { type: 'setSteps'; steps: number }
  | { type: 'newStart' }
  | { type: 'setStepIndex'; i: number };

export const INITIAL: State = {
  data: { ...INITIAL_DATA, dataset: 'moons' },
  layers: 1,
  neurons: 4,
  activation: 'tanh',
  learningRate: 1,
  steps: 1000,
  seed: 1,
  stepIndex: SHOW_LAST,
};

const whole = (value: number, range: Domain, fallback: number) => (Number.isFinite(value) ? clamp(Math.round(value), range) : fallback);

export function reduce(state: State, action: Action): State {
  const fresh = (next: Partial<State>): State => ({ ...state, ...next, stepIndex: SHOW_LAST });
  switch (action.type) {
    case 'reset':
      return INITIAL;
    case 'data':
      return fresh({ data: reduceData(state.data, action.action, POINT_CAP) });
    case 'setLayers':
      return fresh({ layers: whole(action.layers, LAYER_RANGE, INITIAL.layers) });
    case 'setNeurons':
      return fresh({ neurons: whole(action.neurons, NEURON_RANGE, INITIAL.neurons) });
    case 'setActivation':
      return fresh({ activation: action.activation });
    case 'setLearningRate':
      return fresh({ learningRate: Number.isFinite(action.learningRate) ? clamp(action.learningRate, LEARNING_RATE_RANGE) : INITIAL.learningRate });
    case 'setSteps':
      // whole hundreds, so that every frame of the playback stands for the same number of steps
      return fresh({ steps: Number.isFinite(action.steps) ? clamp(Math.round(action.steps / 100) * 100, STEP_RANGE) : INITIAL.steps });
    case 'newStart':
      return fresh({ seed: state.seed + 1 });
    case 'setStepIndex':
      return { ...state, stepIndex: Number.isFinite(action.i) ? Math.max(0, Math.round(action.i)) : state.stepIndex };
  }
}

/** The inputs are brought to mean 0 and spread 1 before training (see the lesson on feature scaling). */
export type Scale = { mean: [number, number]; spread: [number, number] };
export type Run = { frames: TrainingFrame[]; blewUp: boolean; scale: Scale };

function scaleOf(points: Point[]): Scale {
  const n = Math.max(1, points.length);
  const mean: [number, number] = [points.reduce((sum, p) => sum + p.x, 0) / n, points.reduce((sum, p) => sum + p.y, 0) / n];
  const spreadOf = (pick: (p: Point) => number, middle: number) => Math.sqrt(points.reduce((sum, p) => sum + (pick(p) - middle) * (pick(p) - middle), 0) / n);
  const spread: [number, number] = [spreadOf((p) => p.x, mean[0]), spreadOf((p) => p.y, mean[1])];
  // an input that is the same for every point has no spread: it is only moved, not stretched
  return { mean, spread: [spread[0] > 0 ? spread[0] : 1, spread[1] > 0 ? spread[1] : 1] };
}

const scaled = (scale: Scale, p: Point): number[] => [(p.x - scale.mean[0]) / scale.spread[0], (p.y - scale.mean[1]) / scale.spread[1]];

/** The chance of group 1 that a network of this run gives at a place of the graph. */
export function chanceAt(run: Run, network: Network, p: Point): number {
  return predictChance(network, scaled(run.scale, p));
}

export const sizesOf = (state: State): number[] => [2, ...new Array<number>(state.layers).fill(state.neurons), 1];

/** The whole training run. It does not depend on which step is shown. Null when the data does not have exactly two groups. */
export function computeRun(state: State): Run | null {
  const points = pointsOf(state.data);
  if (classCount(points) !== 2) return null;
  const scale = scaleOf(points);
  const rows = points.map((p) => scaled(scale, p));
  const labels = points.map((p) => (p.label === 1 ? 1 : 0));
  const start = createNetwork(sizesOf(state), state.activation as Activation, state.seed);
  const run = trainNetwork(start, rows, labels, { learningRate: state.learningRate, steps: state.steps, seed: state.seed, keepEvery: Math.max(1, Math.round(state.steps / FRAMES)) });
  return { ...run, scale };
}

export type View = {
  points: PlotPoint[];
  xDomain: Domain;
  yDomain: Domain;
  /** the group that the shown network answers at every place; null without a network */
  regions: PlotHeatmap | null;
  /** the neurons of every layer, the two inputs first */
  sizes: number[];
  network: Network | null;
  /** the frame of the playback, and the training step that it stands for */
  step: number;
  lastStep: number;
  trainingStep: number;
  stepText: string;
  loss: number | null;
  /** the loss up to the frame shown: x = training step */
  lossCurve: Point[];
  lossTop: number;
  accuracy: number | null;
  /** only for ReLU: how many hidden neurons give 0 for every point (they cannot learn any more) */
  deadNeurons: { dead: number; total: number } | null;
  /** for the 3D graph: the chance over the whole graph, and every data point at the height of its group (0 or 1) */
  surface: { x: number[]; y: number[]; z: number[][]; points: { x: number; y: number; z: number }[] };
  message: PlaygroundMessage | null;
};

const IDENTITY_TEXT = 'Without an activation function, all the layers together are only one weighted sum. The border is one straight line, however many neurons there are.';

export function view(state: State, run: Run | null = computeRun(state)): View {
  const data = pointsOf(state.data);
  const { xDomain, yDomain } = domainsOf(state.data);
  const groups = classCount(data);
  const along = ([low, high]: Domain) => Array.from({ length: SURFACE_GRID }, (_, i) => low + ((high - low) * i) / (SURFACE_GRID - 1));
  const gridX = along(xDomain);
  const gridY = along(yDomain);
  const surfaceOf = (chance: (p: Point) => number) => ({
    x: gridX,
    y: gridY,
    z: gridY.map((y) => gridX.map((x) => chance({ x, y }))),
    points: data.map((p) => ({ x: p.x, y: p.y, z: p.label === 1 ? 1 : 0 })),
  });
  const common = {
    points: data.map((p): PlotPoint => ({ x: p.x, y: p.y, series: p.label, shape: CLASS_SHAPES[p.label] })),
    xDomain,
    yDomain,
    sizes: sizesOf(state),
  };

  if (!run || run.frames.length === 0) {
    const text = groups > 2 ? `The network on this page sorts into exactly two groups. This data has ${groups} groups.` : 'The network needs examples of two groups.';
    return {
      ...common,
      regions: null,
      network: null,
      step: 0,
      lastStep: 0,
      trainingStep: 0,
      stepText: 'No training.',
      loss: null,
      lossCurve: [],
      lossTop: 1,
      accuracy: null,
      deadNeurons: null,
      surface: surfaceOf(() => 0.5),
      message: { tone: 'info', text },
    };
  }

  const lastStep = run.frames.length - 1;
  const step = Math.min(state.stepIndex, lastStep);
  const shown = run.frames[step];
  const chance = (p: Point) => chanceAt(run, shown.network, p);
  const rows = data.map((p) => scaled(run.scale, p));
  const isAtEnd = step === lastStep;

  let deadNeurons: View['deadNeurons'] = null;
  if (shown.network.hidden === 'relu') {
    const total = shown.network.layers.slice(0, -1).reduce((sum, layer) => sum + layer.biases.length, 0);
    deadNeurons = { dead: Math.round(deadShare(shown.network, rows) * total), total };
  }

  let message: PlaygroundMessage | null = null;
  if (run.blewUp) message = { tone: 'warning', text: 'The steps got too big and the model blew up. Try a smaller learning rate.' };
  else if (deadNeurons && deadNeurons.total > 0 && deadNeurons.dead === deadNeurons.total) {
    message = { tone: 'info', text: 'Every ReLU neuron gives 0 for every point. No weight gets a signal any more, so the network cannot learn. Try a new random start or a smaller learning rate.' };
  } else if (shown.network.hidden === 'identity') message = { tone: 'info', text: IDENTITY_TEXT };
  else if (isAtEnd && lastStep > 0 && shown.loss > run.frames[0].loss * 0.98) {
    message = { tone: 'info', text: 'The loss has hardly fallen. The network is stuck or learns very slowly. Try more steps, a bigger learning rate, another activation function or a new random start.' };
  }

  let stepText = `Step ${shown.step}.`;
  if (shown.step === 0) stepText = 'Start: the weights are small random numbers.';
  else if (isAtEnd) stepText = run.blewUp ? `Stopped at step ${shown.step}.` : `Finished after ${shown.step} steps.`;

  return {
    ...common,
    regions: { kind: 'classes', values: regionGrid((p) => (chance(p) >= 0.5 ? 1 : 0), xDomain, yDomain) },
    network: shown.network,
    step,
    lastStep,
    trainingStep: shown.step,
    stepText,
    loss: shown.loss,
    lossCurve: run.frames.slice(0, step + 1).map((frame) => ({ x: frame.step, y: frame.loss })),
    lossTop: Math.max(1, ...run.frames.map((frame) => frame.loss)) * 1.05,
    accuracy: data.filter((p) => chance(p) >= 0.5 === (p.label === 1)).length / data.length,
    deadNeurons,
    surface: surfaceOf(chance),
    message,
  };
}

// ---------- Part 2: the activation functions ----------

export const ACTIVATION_DOMAIN: Domain = [-6, 6];
export const ACTIVATION_NAMES: { id: Activation; name: string }[] = [
  { id: 'step', name: 'Step' },
  { id: 'sigmoid', name: 'Sigmoid' },
  { id: 'tanh', name: 'Tanh' },
  { id: 'relu', name: 'ReLU' },
];
const CURVE_POINTS = 241;

export type ActivationView = {
  z: number;
  /** each function over the whole graph, and its slope */
  curves: PlotPath[];
  slopes: PlotPath[];
  /** the value of each function at the chosen input, as a point on its curve */
  marks: PlotPoint[];
  slopeMarks: PlotPoint[];
  rows: { id: Activation; name: string; value: number; slope: number }[];
};

const curveOf = (calculate: (z: number) => number): Point[] =>
  Array.from({ length: CURVE_POINTS }, (_, i) => {
    const z = ACTIVATION_DOMAIN[0] + ((ACTIVATION_DOMAIN[1] - ACTIVATION_DOMAIN[0]) * i) / (CURVE_POINTS - 1);
    return { x: z, y: calculate(z) };
  });

// the curves never change, so they are made once
const CURVES: PlotPath[] = ACTIVATION_NAMES.map(({ id, name }, series) => ({ id, points: curveOf((z) => activate(id, z)), series, label: name }));
const SLOPES: PlotPath[] = ACTIVATION_NAMES.map(({ id, name }, series) => ({ id, points: curveOf((z) => slopeOf(id, z)), series, label: `Slope of ${name}` }));

export function activationView(input: number): ActivationView {
  const z = Number.isFinite(input) ? clamp(input, ACTIVATION_DOMAIN) : 0;
  const rows = ACTIVATION_NAMES.map(({ id, name }) => ({ id, name, value: activate(id, z), slope: slopeOf(id, z) }));
  return {
    z,
    curves: CURVES,
    slopes: SLOPES,
    marks: rows.map((row, series) => ({ x: z, y: row.value, series, shape: CLASS_SHAPES[series] })),
    slopeMarks: rows.map((row, series) => ({ x: z, y: row.slope, series, shape: CLASS_SHAPES[series] })),
    rows,
  };
}
