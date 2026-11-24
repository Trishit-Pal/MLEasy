// State and drawing data for the backpropagation lesson: one small network (2 inputs, 2 hidden neurons, 1 output),
// one training example, and the four stages of one training step: forward pass, loss, backward pass, update.

import { clamp, type Domain } from '../components/plot/geometry';
import { short } from '../components/plot/format';
import { activate, backward, forward, slopeOf, type Network } from '../ml/mlp';
import type { Point } from '../ml/linearRegression';

export type Hidden = 'relu' | 'sigmoid' | 'tanh';
export const HIDDEN_NAMES: Record<Hidden, string> = { relu: 'ReLU', sigmoid: 'the sigmoid', tanh: 'tanh' };

export const PARAM_RANGE: Domain = [-5, 5];
export const INPUT_RANGE: Domain = [-3, 3];
export const LEARNING_RATE_RANGE: Domain = [0.01, 1];
export const STAGES = ['1. Forward pass', '2. Loss', '3. Backward pass', '4. Update'];
const HISTORY_CAP = 60;
/** The size of the small change in the check. */
export const NUDGE = 1e-4;
const AGREES_WITHIN = 1e-5;

/** The nine numbers that the network learns, in the order of the state. */
export const PARAM_NAMES: { name: string; what: string }[] = [
  { name: 'w₁₁', what: 'weight from x₁ to hidden neuron 1' },
  { name: 'w₁₂', what: 'weight from x₂ to hidden neuron 1' },
  { name: 'b₁', what: 'bias of hidden neuron 1' },
  { name: 'w₂₁', what: 'weight from x₁ to hidden neuron 2' },
  { name: 'w₂₂', what: 'weight from x₂ to hidden neuron 2' },
  { name: 'b₂', what: 'bias of hidden neuron 2' },
  { name: 'v₁', what: 'weight from hidden neuron 1 to the output' },
  { name: 'v₂', what: 'weight from hidden neuron 2 to the output' },
  { name: 'c', what: 'bias of the output neuron' },
];

export type State = {
  params: number[];
  x: [number, number];
  label: 0 | 1;
  activation: Hidden;
  learningRate: number;
  /** 0 = forward pass, 1 = loss, 2 = backward pass, 3 = update */
  stage: number;
  /** which of the nine numbers is nudged in the check */
  checkIndex: number;
  /** the loss before each step that was taken (the newest last) */
  history: number[];
  stepsTaken: number;
};

export type Action =
  | { type: 'reset' }
  | { type: 'setParam'; index: number; value: number }
  | { type: 'setInput'; index: number; value: number }
  | { type: 'setLabel'; label: 0 | 1 }
  | { type: 'setActivation'; activation: Hidden }
  | { type: 'setLearningRate'; learningRate: number }
  | { type: 'setStage'; stage: number }
  | { type: 'setCheck'; index: number }
  | { type: 'takeStep' };

export const INITIAL: State = {
  params: [1, -1, 0, 0.5, 0.5, -1, 1, -2, 0.5],
  x: [2, 1],
  label: 1,
  activation: 'relu',
  learningRate: 0.1,
  stage: 0,
  checkIndex: 0,
  history: [],
  stepsTaken: 0,
};

const networkOf = (params: number[], hidden: Hidden): Network => ({
  hidden,
  layers: [
    { weights: [[params[0], params[1]], [params[3], params[4]]], biases: [params[2], params[5]] },
    { weights: [[params[6], params[7]]], biases: [params[8]] },
  ],
});

/** ln(1 + e^z), written so that a big z cannot overflow. */
const softplus = (z: number) => Math.log1p(Math.exp(-Math.abs(z))) + Math.max(z, 0);

/**
 * −ln(chance of the right answer), calculated from the sum z of the output neuron. It needs no clamp of the chance
 * (logLossOf clamps it to [1e-12, 1 − 1e-12]), so the loss stays true for a network that is completely sure and wrong.
 */
const lossOf = (state: State, params: number[] = state.params) => {
  const z = forward(networkOf(params, state.activation), state.x).z[1][0];
  return softplus(state.label === 1 ? -z : z);
};

/** The gradient of each of the nine numbers, in the order of the state. */
function gradientsOf(state: State): number[] {
  const { gradients } = backward(networkOf(state.params, state.activation), state.x, state.label);
  const [first, second] = gradients;
  // "+ 0" turns a minus zero (a negative error signal times an input of 0) into a plain 0
  return [first.weights[0][0], first.weights[0][1], first.biases[0], first.weights[1][0], first.weights[1][1], first.biases[1], second.weights[0][0], second.weights[0][1], second.biases[0]].map((value) => value + 0);
}

const updatedOf = (state: State): number[] => {
  const gradients = gradientsOf(state);
  return state.params.map((value, i) => clamp(value - state.learningRate * gradients[i], PARAM_RANGE));
};

export function reduce(state: State, action: Action): State {
  switch (action.type) {
    case 'reset':
      return INITIAL;
    case 'setParam': {
      if (!Number.isInteger(action.index) || action.index < 0 || action.index >= state.params.length || !Number.isFinite(action.value)) return state;
      return { ...state, params: state.params.map((value, i) => (i === action.index ? clamp(action.value, PARAM_RANGE) : value)), stage: 0 };
    }
    case 'setInput': {
      if ((action.index !== 0 && action.index !== 1) || !Number.isFinite(action.value)) return state;
      const x: [number, number] = [state.x[0], state.x[1]];
      x[action.index] = clamp(action.value, INPUT_RANGE);
      return { ...state, x, stage: 0 };
    }
    case 'setLabel':
      return { ...state, label: action.label === 1 ? 1 : 0, stage: 0 };
    case 'setActivation':
      return { ...state, activation: action.activation, stage: 0 };
    case 'setLearningRate':
      return { ...state, learningRate: Number.isFinite(action.learningRate) ? clamp(action.learningRate, LEARNING_RATE_RANGE) : INITIAL.learningRate };
    case 'setStage':
      return { ...state, stage: Number.isFinite(action.stage) ? clamp(Math.round(action.stage), [0, STAGES.length - 1]) : 0 };
    case 'setCheck':
      return { ...state, checkIndex: Number.isFinite(action.index) ? clamp(Math.round(action.index), [0, PARAM_NAMES.length - 1]) : state.checkIndex };
    case 'takeStep':
      return { ...state, params: updatedOf(state), history: [...state.history, lossOf(state)].slice(-HISTORY_CAP), stepsTaken: state.stepsTaken + 1, stage: 0 };
  }
}

export type NeuronNumbers = { id: 'h1' | 'h2' | 'out'; name: string; z: number; a: number; /** the slope of its activation function at z */ slope: number; delta: number };

export type View = {
  network: Network;
  stage: number;
  stageName: string;
  /** what the stages that come after the forward pass show */
  visible: { loss: boolean; backward: boolean; update: boolean };
  neurons: NeuronNumbers[];
  chance: number;
  loss: number;
  params: { name: string; what: string; value: number; gradient: number; updated: number }[];
  /** the loss with the updated numbers */
  newLoss: number;
  /** the calculation of the stage that is shown, line by line */
  calc: string[];
  /** things that the learner should know about the numbers on the screen (a neuron that gives 0, an input of 0) */
  notes: string[];
  check: {
    index: number;
    name: string;
    lossUp: number;
    lossDown: number;
    /** (loss with the number a little bigger − loss with it a little smaller) ÷ (two nudges) */
    slope: number;
    gradient: number;
    agrees: boolean;
    note: string | null;
  };
  /** the loss before every step taken, and last the loss now: x counts the steps */
  lossHistory: Point[];
  stepsTaken: number;
};

/** A number inside a sum or product: a negative one gets brackets. */
const inLine = (value: number) => (value < 0 ? `(${short(value)})` : short(value));

/** A chance as the learner reads it. The true chance is never exactly 0 or 1, so one that rounds to 0 or 1 is "almost" that. */
const chanceText = (chance: number) => (chance < 0.0005 ? 'almost 0 (less than 0.0005)' : short(chance) === '1' ? 'almost 1' : short(chance));

export function view(state: State): View {
  const numbers = numbersOf(state);
  const { network, z, a, deltas, gradients, updated, chance, loss, newLoss, slopes } = numbers;
  const p = state.params;
  return {
    network,
    stage: state.stage,
    stageName: STAGES[state.stage],
    visible: { loss: state.stage >= 1, backward: state.stage >= 2, update: state.stage >= 3 },
    neurons: [
      { id: 'h1', name: 'Hidden neuron 1', z: z[0][0], a: a[1][0], slope: slopes[0], delta: deltas[0][0] },
      { id: 'h2', name: 'Hidden neuron 2', z: z[0][1], a: a[1][1], slope: slopes[1], delta: deltas[0][1] },
      { id: 'out', name: 'Output neuron', z: z[1][0], a: chance, slope: chance * (1 - chance), delta: deltas[1][0] },
    ],
    chance,
    loss,
    params: PARAM_NAMES.map(({ name, what }, i) => ({ name, what, value: p[i], gradient: gradients[i], updated: updated[i] })),
    newLoss,
    calc: calcLines(state, numbers),
    notes: notesFor(state, z),
    check: checkFor(state, z, gradients),
    lossHistory: [...state.history, loss].map((value, i, all) => ({ x: state.stepsTaken - (all.length - 1) + i, y: value })),
    stepsTaken: state.stepsTaken,
  };
}

/** Every number of one training step for the state: the forward pass, the error signals, the gradients and the update. */
type StepNumbers = {
  network: Network;
  z: number[][];
  a: number[][];
  deltas: number[][];
  gradients: number[];
  updated: number[];
  chance: number;
  loss: number;
  newLoss: number;
  /** the slopes of the activation function of the two hidden neurons */
  slopes: [number, number];
};

function numbersOf(state: State): StepNumbers {
  const network = networkOf(state.params, state.activation);
  const { z, a } = forward(network, state.x);
  const updated = updatedOf(state);
  return {
    network,
    z,
    a,
    deltas: backward(network, state.x, state.label).deltas.map((layer) => layer.map((value) => value + 0)), // "+ 0": see gradientsOf
    gradients: gradientsOf(state),
    updated,
    chance: a[2][0],
    loss: lossOf(state),
    newLoss: lossOf(state, updated),
    slopes: [slopeOf(state.activation, z[0][0]), slopeOf(state.activation, z[0][1])],
  };
}

/** The calculation of the stage that is shown, line by line. */
function calcLines(state: State, numbers: StepNumbers): string[] {
  if (state.stage === 0) return forwardLines(state, numbers);
  if (state.stage === 1) {
    const named = chanceText(state.label === 1 ? numbers.chance : 1 - numbers.chance);
    const inLn = named.startsWith('almost') ? 'this chance' : named;
    return [`The right answer is ${state.label}, and the network gave it a chance of ${named}. Loss = −ln(${inLn}) = ${short(numbers.loss)}`];
  }
  if (state.stage === 2) return backwardLines(state, numbers);
  return updateLines(state, numbers);
}

function forwardLines(state: State, { z, a, chance }: StepNumbers): string[] {
  const [p, x] = [state.params, state.x];
  const hiddenName = HIDDEN_NAMES[state.activation];
  return [
    `Hidden neuron 1: z = ${inLine(p[0])} × ${inLine(x[0])} + ${inLine(p[1])} × ${inLine(x[1])} + ${inLine(p[2])} = ${short(z[0][0])}, and ${hiddenName} gives ${short(a[1][0])}`,
    `Hidden neuron 2: z = ${inLine(p[3])} × ${inLine(x[0])} + ${inLine(p[4])} × ${inLine(x[1])} + ${inLine(p[5])} = ${short(z[0][1])}, and ${hiddenName} gives ${short(a[1][1])}`,
    `Output neuron: z = ${inLine(p[6])} × ${inLine(a[1][0])} + ${inLine(p[7])} × ${inLine(a[1][1])} + ${inLine(p[8])} = ${short(z[1][0])}, and the sigmoid gives the chance ${chanceText(chance)}`,
  ];
}

function backwardLines(state: State, { a, deltas, gradients, chance, slopes }: StepNumbers): string[] {
  const [p, x] = [state.params, state.x];
  const out = deltas[1][0];
  return [
    `Output neuron: δ = chance − answer = ${short(chance)} − ${state.label} = ${short(out)}`,
    `Gradient of v₁ = δ of the output × output of hidden neuron 1 = ${inLine(out)} × ${inLine(a[1][0])} = ${short(gradients[6])}`,
    `Gradient of v₂ = δ of the output × output of hidden neuron 2 = ${inLine(out)} × ${inLine(a[1][1])} = ${short(gradients[7])}`,
    `Gradient of c = δ of the output = ${short(gradients[8])}`,
    `Hidden neuron 1: δ = v₁ × δ of the output × slope = ${inLine(p[6])} × ${inLine(out)} × ${inLine(slopes[0])} = ${short(deltas[0][0])}`,
    `Hidden neuron 2: δ = v₂ × δ of the output × slope = ${inLine(p[7])} × ${inLine(out)} × ${inLine(slopes[1])} = ${short(deltas[0][1])}`,
    `Gradient of w₁₁ = δ of hidden neuron 1 × x₁ = ${inLine(deltas[0][0])} × ${inLine(x[0])} = ${short(gradients[0])}`,
    `Gradient of w₁₂ = δ of hidden neuron 1 × x₂ = ${inLine(deltas[0][0])} × ${inLine(x[1])} = ${short(gradients[1])}`,
    `Gradient of b₁ = δ of hidden neuron 1 = ${short(gradients[2])}`,
    `Gradient of w₂₁ = δ of hidden neuron 2 × x₁ = ${inLine(deltas[0][1])} × ${inLine(x[0])} = ${short(gradients[3])}`,
    `Gradient of w₂₂ = δ of hidden neuron 2 × x₂ = ${inLine(deltas[0][1])} × ${inLine(x[1])} = ${short(gradients[4])}`,
    `Gradient of b₂ = δ of hidden neuron 2 = ${short(gradients[5])}`,
  ];
}

function updateLines(state: State, { gradients, updated, loss, newLoss }: StepNumbers): string[] {
  const p = state.params;
  const lines = PARAM_NAMES.map(({ name }, i) => {
    const result = p[i] - state.learningRate * gradients[i];
    const kept = result === updated[i] ? '' : `, kept at ${short(updated[i])} (the end of the slider)`;
    return `${name}: ${short(p[i])} − ${short(state.learningRate)} × ${inLine(gradients[i])} = ${short(result)}${kept}`;
  });
  return [...lines, `With the new numbers the loss is ${short(newLoss)}. Before it was ${short(loss)}.`];
}

/** Things that the learner should know about the numbers on the screen: a ReLU neuron that gives 0, an input of 0. */
function notesFor(state: State, z: number[][]): string[] {
  const notes: string[] = [];
  if (state.activation === 'relu') {
    [0, 1].forEach((j) => {
      if (z[0][j] <= 0) notes.push(`Hidden neuron ${j + 1} gives 0, because its sum is not positive. The slope of ReLU is 0 there, so no error signal passes through it: its weights and its bias get a gradient of 0.`);
    });
  }
  [0, 1].forEach((i) => {
    if (state.x[i] === 0) notes.push(`The input x${i === 0 ? '₁' : '₂'} is 0. Nothing came in through its weights, so their gradients are 0.`);
  });
  return notes;
}

/** The check: change one number a little in both directions and look at the loss. */
function checkFor(state: State, z: number[][], gradients: number[]): View['check'] {
  const p = state.params;
  const nudged = (by: number) => lossOf(state, p.map((value, i) => (i === state.checkIndex ? value + by : value)));
  const lossUp = nudged(NUDGE);
  const lossDown = nudged(-NUDGE);
  const slope = (lossUp - lossDown) / (2 * NUDGE);
  const agrees = Math.abs(slope - gradients[state.checkIndex]) < AGREES_WITHIN;
  let note: string | null = null;
  if (!agrees) {
    const atKink = state.activation === 'relu' && z[0].some((sum) => Math.abs(sum) < 1e-3);
    note = atKink
      ? 'The sum of a hidden neuron is at 0, the kink of ReLU. To the left of the kink the slope is 0, to the right it is 1. The formula uses 0. The nudge goes to both sides and finds a value between the two.'
      : 'The two numbers differ a little. The loss is strongly curved here, so the nudge is not small enough to show the exact slope.';
  }
  return { index: state.checkIndex, name: PARAM_NAMES[state.checkIndex].name, lossUp, lossDown, slope, gradient: gradients[state.checkIndex], agrees, note };
}

/** The activation of a hidden neuron for a sum, for the readouts of the page. */
export const hiddenOutput = (state: State, sum: number) => activate(state.activation, sum);
