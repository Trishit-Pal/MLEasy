// State and drawing data for the lesson on training tricks.
// Part 1: one fixed network on noisy data with points held back; the learner switches the tricks on and off.
// Part 2: the size of the gradient in every layer of a deeper network, for different starting weights.

import { clamp, type Domain } from '../components/plot/geometry';
import type { PlaygroundMessage } from '../components/plot/PlaygroundFrame';
import type { PlotHeatmap, PlotPoint } from '../components/plot/Plot2D';
import { SHOW_LAST } from '../components/plot/playbackTiming';
import noisyMoons from '../data/datasets/noisy-moons.json';
import { regionGrid, type Labelled } from '../ml/classData';
import type { Point } from '../ml/linearRegression';
import { createNetwork, logLossOf, meanGradients, predictChance, trainNetwork, type Activation, type Network } from '../ml/mlp';

const CLASS_SHAPES = ['circle', 'square'] as const;
export const TRAIN_POINTS: Labelled[] = noisyMoons.train;
export const VALIDATION_POINTS: Labelled[] = noisyMoons.validation;
export const GRAPH_DOMAIN: Domain = [0, 10];

/** The network of this playground: two hidden layers of 8 tanh neurons. It is big enough to learn the noise. */
export const SIZES = [2, 8, 8, 1];
export const STEPS = 1500;
/** The playback has this many frames after the start. */
export const FRAMES = 100;
export const BATCH_SIZES = [1, 8, 16, 32, 80];
export const SCALE_RANGE: Domain = [0, 5];
export const LEARNING_RATE_RANGE: Domain = [0.05, 2];
export const WEIGHT_DECAY_RANGE: Domain = [0, 0.05];
export const DROPOUT_RANGE: Domain = [0, 0.5];
export const PATIENCE_RANGE: Domain = [30, 600];

export type State = {
  /** the size of the random starting weights (1 = the usual size) */
  scale: number;
  batchSize: number;
  learningRate: number;
  weightDecay: number;
  dropout: number;
  earlyStopping: boolean;
  /** how many steps the run waits for a better validation loss before it stops */
  patience: number;
  seed: number;
  stepIndex: number;
};

export type Action =
  | { type: 'reset' }
  | { type: 'setScale'; scale: number }
  | { type: 'setBatchSize'; batchSize: number }
  | { type: 'setLearningRate'; learningRate: number }
  | { type: 'setWeightDecay'; weightDecay: number }
  | { type: 'setDropout'; dropout: number }
  | { type: 'setEarlyStopping'; on: boolean }
  | { type: 'setPatience'; patience: number }
  | { type: 'newStart' }
  | { type: 'setStepIndex'; i: number };

export const INITIAL: State = { scale: 1, batchSize: 80, learningRate: 1, weightDecay: 0, dropout: 0, earlyStopping: false, patience: 150, seed: 1, stepIndex: SHOW_LAST };

const kept = (value: number, range: Domain, fallback: number) => (Number.isFinite(value) ? clamp(value, range) : fallback);

export function reduce(state: State, action: Action): State {
  const fresh = (next: Partial<State>): State => ({ ...state, ...next, stepIndex: SHOW_LAST });
  switch (action.type) {
    case 'reset':
      return INITIAL;
    case 'setScale':
      return fresh({ scale: kept(action.scale, SCALE_RANGE, INITIAL.scale) });
    case 'setBatchSize': {
      if (!Number.isFinite(action.batchSize)) return fresh({ batchSize: INITIAL.batchSize });
      const closest = BATCH_SIZES.reduce((best, size) => (Math.abs(size - action.batchSize) < Math.abs(best - action.batchSize) ? size : best));
      return fresh({ batchSize: closest });
    }
    case 'setLearningRate':
      return fresh({ learningRate: kept(action.learningRate, LEARNING_RATE_RANGE, INITIAL.learningRate) });
    case 'setWeightDecay':
      return fresh({ weightDecay: kept(action.weightDecay, WEIGHT_DECAY_RANGE, INITIAL.weightDecay) });
    case 'setDropout':
      return fresh({ dropout: kept(action.dropout, DROPOUT_RANGE, INITIAL.dropout) });
    case 'setEarlyStopping':
      return fresh({ earlyStopping: action.on === true });
    case 'setPatience':
      return fresh({ patience: Math.round(kept(action.patience, PATIENCE_RANGE, INITIAL.patience)) });
    case 'newStart':
      return fresh({ seed: state.seed + 1 });
    case 'setStepIndex':
      return { ...state, stepIndex: Number.isFinite(action.i) ? Math.max(0, Math.round(action.i)) : state.stepIndex };
  }
}

// The inputs are brought to mean 0 and spread 1, measured on the training points only (the held-back points must not be looked at).
const MEAN: [number, number] = [TRAIN_POINTS.reduce((sum, p) => sum + p.x, 0) / TRAIN_POINTS.length, TRAIN_POINTS.reduce((sum, p) => sum + p.y, 0) / TRAIN_POINTS.length];
const SPREAD: [number, number] = [
  Math.sqrt(TRAIN_POINTS.reduce((sum, p) => sum + (p.x - MEAN[0]) * (p.x - MEAN[0]), 0) / TRAIN_POINTS.length),
  Math.sqrt(TRAIN_POINTS.reduce((sum, p) => sum + (p.y - MEAN[1]) * (p.y - MEAN[1]), 0) / TRAIN_POINTS.length),
];
const scaled = (p: Point): number[] => [(p.x - MEAN[0]) / SPREAD[0], (p.y - MEAN[1]) / SPREAD[1]];
const TRAIN_ROWS = TRAIN_POINTS.map(scaled);
const TRAIN_LABELS = TRAIN_POINTS.map((p) => p.label);
const VALIDATION_ROWS = VALIDATION_POINTS.map(scaled);
const VALIDATION_LABELS = VALIDATION_POINTS.map((p) => p.label);

export type Frame = { step: number; network: Network; loss: number; validationLoss: number };
export type Run = {
  frames: Frame[];
  blewUp: boolean;
  /** the frame with the lowest validation loss */
  bestIndex: number;
  /** true when early stopping ended the run before the last step */
  stopped: boolean;
};

/** The whole training run for the settings. It does not depend on which step is shown. */
export function computeRun(state: State): Run {
  const start = createNetwork(SIZES, 'tanh', state.seed, state.scale);
  const run = trainNetwork(start, TRAIN_ROWS, TRAIN_LABELS, {
    learningRate: state.learningRate,
    steps: STEPS,
    seed: state.seed,
    batchSize: state.batchSize,
    weightDecay: state.weightDecay,
    dropout: state.dropout,
    keepEvery: STEPS / FRAMES,
  });
  let frames: Frame[] = run.frames.map((frame) => ({ ...frame, validationLoss: logLossOf(frame.network, VALIDATION_ROWS, VALIDATION_LABELS) }));

  // early stopping: end the run when the validation loss has not improved for `patience` steps
  let stopped = false;
  if (state.earlyStopping) {
    let best = 0;
    for (let i = 1; i < frames.length; i++) {
      if (frames[i].validationLoss < frames[best].validationLoss) best = i;
      else if (frames[i].step - frames[best].step >= state.patience) {
        stopped = i < frames.length - 1 || !run.blewUp;
        frames = frames.slice(0, i + 1);
        break;
      }
    }
  }
  let bestIndex = 0;
  frames.forEach((frame, i) => {
    if (frame.validationLoss < frames[bestIndex].validationLoss) bestIndex = i;
  });
  return { frames, blewUp: run.blewUp, bestIndex, stopped: stopped && frames.length < run.frames.length };
}

export type View = {
  /** the 80 training points, then the 80 held-back points (with a ring) */
  points: PlotPoint[];
  regions: PlotHeatmap;
  step: number;
  lastStep: number;
  trainingStep: number;
  stepText: string;
  trainLoss: number;
  validationLoss: number;
  trainAccuracy: number;
  validationAccuracy: number;
  /** the root of the sum of all the squared weights: one number for "how big are the weights" */
  weightSize: number;
  trainCurve: Point[];
  validationCurve: Point[];
  lossTop: number;
  /** the step with the lowest validation loss of the whole run */
  best: { step: number; loss: number };
  /** the network that would be used: the best step with early stopping, else the last step */
  kept: { step: number; validationLoss: number; validationAccuracy: number };
  message: PlaygroundMessage | null;
};

const accuracyOf = (network: Network, rows: number[][], labels: number[]) => rows.filter((row, i) => (predictChance(network, row) >= 0.5 ? 1 : 0) === labels[i]).length / rows.length;

const POINTS: PlotPoint[] = [
  ...TRAIN_POINTS.map((p): PlotPoint => ({ x: p.x, y: p.y, series: p.label, shape: CLASS_SHAPES[p.label] })),
  ...VALIDATION_POINTS.map((p): PlotPoint => ({ x: p.x, y: p.y, series: p.label, shape: CLASS_SHAPES[p.label], ring: true })),
];

export function view(state: State, run: Run = computeRun(state)): View {
  const lastStep = run.frames.length - 1;
  const step = Math.min(state.stepIndex, lastStep);
  const shown = run.frames[step];
  const best = run.frames[run.bestIndex];
  const keptFrame = state.earlyStopping ? best : run.frames[lastStep];
  const isAtEnd = step === lastStep;

  let message: PlaygroundMessage | null = null;
  if (run.blewUp) message = { tone: 'warning', text: 'The steps got too big and the model blew up. Try a smaller learning rate.' };
  else if (state.scale === 0) {
    message = { tone: 'info', text: 'All the weights start at 0. Then every neuron of a layer calculates the same thing and gets the same gradient, so the neurons can never become different. The network does not learn.' };
  } else if (isAtEnd && lastStep > 0 && !run.stopped && shown.loss > run.frames[0].loss * 0.98) {
    message = { tone: 'info', text: 'The training loss has hardly fallen. Try another size of the starting weights, or another learning rate.' };
  }

  let stepText = `Step ${shown.step}.`;
  if (shown.step === 0) stepText = 'Start: random weights.';
  else if (isAtEnd && run.blewUp) stepText = `Stopped at step ${shown.step}.`;
  else if (isAtEnd && run.stopped) stepText = `Stopped early at step ${shown.step}: the validation loss was last better at step ${best.step}.`;
  else if (isAtEnd) stepText = `Finished after ${shown.step} steps.`;

  return {
    points: POINTS,
    regions: { kind: 'classes', values: regionGrid((p) => (predictChance(shown.network, scaled(p)) >= 0.5 ? 1 : 0), GRAPH_DOMAIN, GRAPH_DOMAIN) },
    step,
    lastStep,
    trainingStep: shown.step,
    stepText,
    trainLoss: shown.loss,
    validationLoss: shown.validationLoss,
    trainAccuracy: accuracyOf(shown.network, TRAIN_ROWS, TRAIN_LABELS),
    validationAccuracy: accuracyOf(shown.network, VALIDATION_ROWS, VALIDATION_LABELS),
    weightSize: Math.sqrt(shown.network.layers.reduce((sum, layer) => sum + layer.weights.flat().reduce((inner, weight) => inner + weight * weight, 0), 0)),
    trainCurve: run.frames.slice(0, step + 1).map((frame) => ({ x: frame.step, y: frame.loss })),
    validationCurve: run.frames.slice(0, step + 1).map((frame) => ({ x: frame.step, y: frame.validationLoss })),
    lossTop: Math.min(3, Math.max(1, ...run.frames.flatMap((frame) => [frame.loss, frame.validationLoss]))) * 1.05,
    best: { step: best.step, loss: best.validationLoss },
    kept: { step: keptFrame.step, validationLoss: keptFrame.validationLoss, validationAccuracy: accuracyOf(keptFrame.network, VALIDATION_ROWS, VALIDATION_LABELS) },
    message,
  };
}

// ---------- Part 2: the gradient in every layer of a deep network ----------

/** Eight hidden layers of 16 neurons and the output neuron: nine layers of weights. */
const DEEP_SIZES = [2, 16, 16, 16, 16, 16, 16, 16, 16, 1];
export const DEEP_LAYERS = DEEP_SIZES.length - 1;
export const DEEP_SCALE_RANGE: Domain = [0.1, 3];
export type DeepActivation = 'relu' | 'tanh' | 'sigmoid';
/** Sizes below this are drawn at the bottom of the graph (the power of ten of "nothing"). */
const SMALLEST_POWER = -14;

export type DeepView = {
  scale: number;
  /** the mean size of the gradient of the weights of each layer, from the layer next to the inputs (1) to the output (9) */
  sizes: number[];
  /** x = layer, y = the power of ten of that size (−3 stands for 0.001) */
  curve: Point[];
  verdict: string;
};

const deepCache = new Map<string, number[]>();

export function deepView(activation: DeepActivation, scaleInput: number): DeepView {
  const scale = Number.isFinite(scaleInput) ? clamp(Math.round(scaleInput * 10) / 10, [0, DEEP_SCALE_RANGE[1]]) : 1;
  const key = `${activation}:${scale}`;
  let sizes = deepCache.get(key);
  if (!sizes) {
    const network = createNetwork(DEEP_SIZES, activation as Activation, 1, scale);
    sizes = meanGradients(network, TRAIN_ROWS, TRAIN_LABELS).map((layer) => {
      const all = layer.weights.flat();
      const mean = all.reduce((sum, value) => sum + Math.abs(value), 0) / all.length;
      return Number.isFinite(mean) ? mean : 0;
    });
    deepCache.set(key, sizes);
  }
  const first = sizes[0];
  const last = sizes[sizes.length - 1];
  const biggest = Math.max(...sizes);
  let verdict = 'The gradients have a healthy size in every layer. All the layers can learn.';
  if (biggest > 1) verdict = 'The gradients are huge. One step would throw the weights far away. This is called an exploding gradient.';
  else if (biggest < 1e-4) verdict = 'The gradients are almost 0 in every layer. The network would learn very, very slowly.';
  else if (first < last / 1000) verdict = 'The gradient fades on the way back: it is far smaller in the first layers than in the last. The first layers learn almost nothing. This is the vanishing gradient.';
  return {
    scale,
    sizes,
    curve: sizes.map((size, i) => ({ x: i + 1, y: size > 0 ? Math.max(SMALLEST_POWER, Math.log10(size)) : SMALLEST_POWER })),
    verdict,
  };
}
