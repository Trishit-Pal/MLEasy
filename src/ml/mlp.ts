// A small neural network for sorting examples into two groups: layers of neurons, the forward pass,
// the backward pass (backpropagation) with every number in between, and gradient descent that keeps its steps.
// Tested against PyTorch's automatic derivatives (tests/ml/mlp.test.ts).

import { gaussian, mulberry32 } from './rng';
import { shuffledIndexes } from './split';

/** 'identity' means no activation function: the neuron sends on its sum unchanged. It is there to show why one is needed. */
export type Activation = 'step' | 'sigmoid' | 'tanh' | 'relu' | 'identity';

/** One layer: weights[j][i] leads from input i to neuron j, and biases[j] belongs to neuron j. */
export type Layer = { weights: number[][]; biases: number[] };

/** The hidden layers use the chosen activation function. The single output neuron always uses the sigmoid: it gives a chance. */
export type Network = { layers: Layer[]; hidden: Activation };

const sigmoid = (z: number) => (z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z)));
/** A chance is never taken as exactly 0 or 1, so that its logarithm stays a finite number. */
const SAFE = 1e-12;

/** What a neuron sends on, for the sum z that came in. */
export function activate(kind: Activation, z: number): number {
  switch (kind) {
    case 'sigmoid':
      return sigmoid(z);
    case 'tanh':
      return Math.tanh(z);
    case 'relu':
      return z > 0 ? z : 0;
    case 'step':
      return z >= 0 ? 1 : 0;
    case 'identity':
      return z;
  }
}

/** The slope of the activation function at z. The step has no useful slope: it is 0 everywhere, which is why it cannot be trained this way. */
export function slopeOf(kind: Activation, z: number): number {
  switch (kind) {
    case 'sigmoid': {
      const a = sigmoid(z);
      return a * (1 - a);
    }
    case 'tanh':
      return 1 - Math.tanh(z) ** 2;
    case 'relu':
      return z > 0 ? 1 : 0;
    case 'step':
      return 0;
    case 'identity':
      return 1;
  }
}

/**
 * A new network with random starting weights. `sizes` lists the neurons of every layer, the inputs first: [2, 4, 1].
 * A weight is a random number of spread `scale ÷ √(number of inputs of the neuron)`. Biases start at 0.
 */
export function createNetwork(sizes: number[], hidden: Activation, seed: number, scale = 1): Network {
  const rand = mulberry32(seed);
  const layers: Layer[] = [];
  for (let l = 1; l < sizes.length; l++) {
    const spread = scale / Math.sqrt(sizes[l - 1]);
    layers.push({
      weights: Array.from({ length: sizes[l] }, () => Array.from({ length: sizes[l - 1] }, () => gaussian(rand) * spread)),
      biases: new Array<number>(sizes[l]).fill(0),
    });
  }
  return { layers, hidden };
}

const kindOf = (network: Network, layer: number): Activation => (layer === network.layers.length - 1 ? 'sigmoid' : network.hidden);

/** The forward pass: for every layer the sums z and the outputs a. a[0] is the input itself. */
export function forward(network: Network, x: number[]): { z: number[][]; a: number[][] } {
  const z: number[][] = [];
  const a: number[][] = [x];
  network.layers.forEach((layer, l) => {
    const input = a[l];
    const sums = layer.weights.map((row, j) => row.reduce((sum, weight, i) => sum + weight * input[i], layer.biases[j]));
    z.push(sums);
    a.push(sums.map((sum) => activate(kindOf(network, l), sum)));
  });
  return { z, a };
}

/** The chance of group 1 that the network gives for one example. */
export function predictChance(network: Network, x: number[]): number {
  const { a } = forward(network, x);
  return a[a.length - 1][0];
}

/** The log loss (as in logistic regression), as a mean over the rows. */
export function logLossOf(network: Network, rows: number[][], labels: number[]): number {
  if (rows.length === 0) return 0;
  const total = rows.reduce((sum, row, i) => {
    const chance = Math.min(1 - SAFE, Math.max(SAFE, predictChance(network, row)));
    return sum - (labels[i] === 1 ? Math.log(chance) : Math.log(1 - chance));
  }, 0);
  return total / rows.length;
}

/**
 * The backward pass for one example. deltas[l][j] is the error signal of neuron j in layer l: how much the loss
 * changes when the sum z of that neuron changes. The gradient of a weight is the error signal of its neuron times
 * what came in through that weight.
 */
export function backward(network: Network, x: number[], label: number): { deltas: number[][]; gradients: Layer[] } {
  const { z, a } = forward(network, x);
  const last = network.layers.length - 1;
  const deltas: number[][] = new Array(network.layers.length);
  deltas[last] = [a[last + 1][0] - label]; // sigmoid output with the log loss: chance minus the right answer
  for (let l = last - 1; l >= 0; l--) {
    const next = network.layers[l + 1];
    deltas[l] = z[l].map((sum, j) => next.weights.reduce((total, row, k) => total + row[j] * deltas[l + 1][k], 0) * slopeOf(network.hidden, sum));
  }
  const gradients = network.layers.map((_, l) => ({ weights: deltas[l].map((delta) => a[l].map((input) => delta * input)), biases: deltas[l].slice() }));
  return { deltas, gradients };
}

const zerosLike = (network: Network): Layer[] => network.layers.map((layer) => ({ weights: layer.weights.map((row) => row.map(() => 0)), biases: layer.biases.map(() => 0) }));

/**
 * The mean of the gradients over the rows. With weight decay, `weightDecay × weight` is added for every weight
 * (not for the biases): the slope of a penalty of half the weight decay times the sum of the squared weights.
 */
export function meanGradients(network: Network, rows: number[][], labels: number[], weightDecay = 0): Layer[] {
  const sum = zerosLike(network);
  if (rows.length === 0) return sum;
  // The same calculation as backward(), row after row, but added straight into the sums: training calls this very often.
  const last = network.layers.length - 1;
  const share = 1 / rows.length;
  for (let r = 0; r < rows.length; r++) {
    const { z, a } = forward(network, rows[r]);
    let deltas = [a[last + 1][0] - labels[r]];
    for (let l = last; l >= 0; l--) {
      const input = a[l];
      const layerSum = sum[l];
      for (let j = 0; j < deltas.length; j++) {
        const delta = deltas[j] * share;
        const weights = layerSum.weights[j];
        for (let i = 0; i < input.length; i++) weights[i] += delta * input[i];
        layerSum.biases[j] += delta;
      }
      if (l === 0) break;
      const here = network.layers[l].weights;
      const before = new Array<number>(z[l - 1].length);
      for (let i = 0; i < before.length; i++) {
        let total = 0;
        for (let k = 0; k < deltas.length; k++) total += here[k][i] * deltas[k];
        before[i] = total * slopeOf(network.hidden, z[l - 1][i]);
      }
      deltas = before;
    }
  }
  if (weightDecay > 0) sum.forEach((layer, l) => layer.weights.forEach((weights, j) => weights.forEach((_, i) => (weights[i] += weightDecay * network.layers[l].weights[j][i]))));
  return sum;
}

// ---------- Dropout ----------
// During one training step, each hidden neuron is switched off with a chosen chance. The neurons that stay are made
// bigger by the same factor, so that on average the next layer receives as much as before.

/** The forward pass with masks: masks[l][j] multiplies the output of hidden neuron j of layer l (0 = switched off). */
export function forwardMasked(network: Network, x: number[], masks: number[][]): { z: number[][]; a: number[][] } {
  const z: number[][] = [];
  const a: number[][] = [x];
  const last = network.layers.length - 1;
  network.layers.forEach((layer, l) => {
    const input = a[l];
    const sums = layer.weights.map((row, j) => row.reduce((sum, weight, i) => sum + weight * input[i], layer.biases[j]));
    z.push(sums);
    a.push(sums.map((sum, j) => activate(kindOf(network, l), sum) * (l < last ? masks[l][j] : 1)));
  });
  return { z, a };
}

/** The gradients for one example when the hidden neurons are masked. A neuron that is switched off gets no gradient. */
export function maskedGradients(network: Network, x: number[], label: number, masks: number[][]): Layer[] {
  const { z, a } = forwardMasked(network, x, masks);
  const last = network.layers.length - 1;
  const deltas: number[][] = new Array(network.layers.length);
  deltas[last] = [a[last + 1][0] - label];
  for (let l = last - 1; l >= 0; l--) {
    const next = network.layers[l + 1];
    deltas[l] = z[l].map((sum, j) => next.weights.reduce((total, row, k) => total + row[j] * deltas[l + 1][k], 0) * slopeOf(network.hidden, sum) * masks[l][j] + 0);
  }
  return network.layers.map((_, l) => ({ weights: deltas[l].map((delta) => a[l].map((input) => delta * input + 0)), biases: deltas[l].slice() }));
}

/** One random mask for every hidden layer: 0 with the chance `dropout`, else 1 ÷ (1 − dropout). */
export function dropoutMasks(network: Network, dropout: number, rand: () => number): number[][] {
  const kept = dropout > 0 ? 1 / (1 - dropout) : 1;
  return network.layers.slice(0, -1).map((layer) => layer.biases.map(() => (dropout > 0 && rand() < dropout ? 0 : kept)));
}

/** The mean gradient over the rows, with a fresh random mask for every row. */
function meanGradientsWithDropout(network: Network, rows: number[][], labels: number[], weightDecay: number, dropout: number, rand: () => number): Layer[] {
  const sum = zerosLike(network);
  rows.forEach((row, r) => {
    const gradients = maskedGradients(network, row, labels[r], dropoutMasks(network, dropout, rand));
    gradients.forEach((layer, l) => {
      layer.weights.forEach((weights, j) => weights.forEach((value, i) => (sum[l].weights[j][i] += value / rows.length)));
      layer.biases.forEach((value, j) => (sum[l].biases[j] += value / rows.length));
    });
  });
  if (weightDecay > 0) sum.forEach((layer, l) => layer.weights.forEach((weights, j) => weights.forEach((_, i) => (weights[i] += weightDecay * network.layers[l].weights[j][i]))));
  return sum;
}

/** The share of the hidden ReLU neurons that give 0 for every row: such a neuron gets no gradient and can never learn again. */
export function deadShare(network: Network, rows: number[][]): number {
  if (network.hidden !== 'relu' || rows.length === 0 || network.layers.length < 2) return 0;
  const outputs = rows.map((row) => forward(network, row).a);
  let dead = 0;
  let total = 0;
  for (let l = 1; l < network.layers.length; l++) {
    for (let j = 0; j < network.layers[l - 1].biases.length; j++) {
      total++;
      if (outputs.every((a) => a[l][j] === 0)) dead++;
    }
  }
  return total > 0 ? dead / total : 0;
}

export type TrainingOptions = {
  learningRate: number;
  steps: number;
  seed: number;
  /** how many rows each step looks at; by default all of them */
  batchSize?: number;
  weightDecay?: number;
  /** the chance (0 … 0.9) that a hidden neuron is switched off in a training step; the loss of a frame is always measured without it */
  dropout?: number;
  /** keep only every n-th step for playback (the start and the last step are always kept) */
  keepEvery?: number;
};

export type TrainingFrame = { step: number; network: Network; loss: number };
export type TrainingRun = { frames: TrainingFrame[]; /** true when the numbers stopped being finite and the run was cut short */ blewUp: boolean };

const isFiniteNetwork = (network: Network) => network.layers.every((layer) => layer.biases.every(Number.isFinite) && layer.weights.every((row) => row.every(Number.isFinite)));

/** Gradient descent. Every kept step holds its own copy of the network, so the run can be played back. */
export function trainNetwork(start: Network, rows: number[][], labels: number[], options: TrainingOptions): TrainingRun {
  const steps = Number.isFinite(options.steps) ? Math.max(0, Math.round(options.steps)) : 0;
  const learningRate = Number.isFinite(options.learningRate) ? options.learningRate : 0;
  const keepEvery = Math.max(1, Math.round(options.keepEvery ?? 1));
  const wanted = Math.round(options.batchSize ?? rows.length);
  const batchSize = wanted >= 1 && wanted < rows.length ? wanted : rows.length;
  const frames: TrainingFrame[] = [{ step: 0, network: start, loss: logLossOf(start, rows, labels) }];
  if (rows.length === 0) return { frames, blewUp: false };

  const dropout = Number.isFinite(options.dropout) ? Math.min(0.9, Math.max(0, options.dropout ?? 0)) : 0;
  const maskRandom = mulberry32(options.seed + 7919);

  let network = start;
  let order = shuffledIndexes(rows.length, options.seed);
  let cursor = 0;
  for (let step = 1; step <= steps; step++) {
    let batchRows = rows;
    let batchLabels = labels;
    if (batchSize < rows.length) {
      if (cursor + batchSize > order.length) {
        // one pass over the data is finished: shuffle again for the next pass
        order = shuffledIndexes(rows.length, options.seed + step);
        cursor = 0;
      }
      const chosen = order.slice(cursor, cursor + batchSize);
      cursor += batchSize;
      batchRows = chosen.map((i) => rows[i]);
      batchLabels = chosen.map((i) => labels[i]);
    }
    const gradients =
      dropout > 0
        ? meanGradientsWithDropout(network, batchRows, batchLabels, options.weightDecay ?? 0, dropout, maskRandom)
        : meanGradients(network, batchRows, batchLabels, options.weightDecay ?? 0);
    const next: Network = {
      hidden: network.hidden,
      layers: network.layers.map((layer, l) => ({
        weights: layer.weights.map((row, j) => row.map((weight, i) => weight - learningRate * gradients[l].weights[j][i])),
        biases: layer.biases.map((bias, j) => bias - learningRate * gradients[l].biases[j]),
      })),
    };
    if (!isFiniteNetwork(next)) return { frames, blewUp: true };
    network = next;
    if (step % keepEvery === 0 || step === steps) {
      // the loss is only calculated for the steps that are kept: it costs as much as half a step
      const loss = logLossOf(network, rows, labels);
      if (!Number.isFinite(loss)) return { frames, blewUp: true };
      frames.push({ step, network, loss });
    }
  }
  return { frames, blewUp: false };
}
