// A small neural network for sorting examples into two groups: layers of neurons, the forward pass, and the
// backward pass (backpropagation) with every number in between. The fast gradients over many rows and dropout are in
// mlpGradients.ts, and gradient descent that keeps its steps is in mlpTraining.ts.
// Tested against PyTorch's automatic derivatives (tests/ml/mlp.test.ts).

import { sigmoid } from './logistic';
import { gaussian, mulberry32 } from './rng';

/** 'identity' means no activation function: the neuron sends on its sum unchanged. It is there to show why one is needed. */
export type Activation = 'step' | 'sigmoid' | 'tanh' | 'relu' | 'identity';

/** One layer: weights[j][i] leads from input i to neuron j, and biases[j] belongs to neuron j. */
export type Layer = { weights: number[][]; biases: number[] };

/** The hidden layers use the chosen activation function. The single output neuron always uses the sigmoid: it gives a chance. */
export type Network = { layers: Layer[]; hidden: Activation };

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
