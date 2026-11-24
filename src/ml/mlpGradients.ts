// The gradients of the small neural network over many rows at once, as training needs them, and the random masks of
// dropout. The same calculation as backward() in mlp.ts, but written for speed: training calls it very often.
// Tested against PyTorch's automatic derivatives (tests/ml/mlp.test.ts).

import { activate, slopeOf, type Layer, type Network } from './mlp';

/** The work tables that every row reuses: the outputs a, the error signals and the slopes of every layer. */
type WorkTables = { a: Float64Array[]; deltas: Float64Array[]; slopes: Float64Array[] };

const zerosLike = (network: Network): Layer[] => network.layers.map((layer) => ({ weights: layer.weights.map((row) => row.map(() => 0)), biases: layer.biases.map(() => 0) }));
const tableOf = (network: Network): Float64Array[] => network.layers.map((layer) => new Float64Array(layer.biases.length));

/**
 * The mean of the gradients over the rows. With weight decay, `weightDecay × weight` is added for every weight
 * (not for the biases): the slope of a penalty of half the weight decay times the sum of the squared weights.
 * With `maskOf` (dropout), it is called once for every row, and its masks switch hidden neurons of that row off.
 */
export function meanGradients(network: Network, rows: number[][], labels: number[], weightDecay = 0, maskOf: (() => number[][]) | null = null): Layer[] {
  const sum = zerosLike(network);
  if (rows.length === 0) return sum;
  const share = 1 / rows.length;
  // one set of work tables for all the rows
  const tables: WorkTables = { a: tableOf(network), deltas: tableOf(network), slopes: tableOf(network) };
  for (let r = 0; r < rows.length; r++) {
    const masks = maskOf ? maskOf() : null;
    forwardRow(network, rows[r], masks, tables);
    addRowGradients(network, rows[r], labels[r], share, masks, tables, sum);
  }
  const layers = network.layers;
  if (weightDecay > 0) sum.forEach((layer, l) => layer.weights.forEach((weights, j) => weights.forEach((_, i) => (weights[i] += weightDecay * layers[l].weights[j][i]))));
  return sum;
}

/** The forward pass of one row into the work tables: the output of every neuron, and the slope of every hidden neuron. */
function forwardRow(network: Network, row: number[], masks: number[][] | null, { a, slopes }: WorkTables): void {
  const layers = network.layers;
  const last = layers.length - 1;
  const hidden = network.hidden;
  for (let l = 0; l <= last; l++) {
    const input = l === 0 ? row : a[l - 1];
    const { weights, biases } = layers[l];
    const kind = l === last ? 'sigmoid' : hidden;
    for (let j = 0; j < biases.length; j++) {
      const weightsIn = weights[j];
      let total = biases[j];
      for (let i = 0; i < weightsIn.length; i++) total += weightsIn[i] * input[i];
      const out = activate(kind, total);
      // the slope is taken from the output where that saves a second call of tanh or exp
      if (l < last) slopes[l][j] = hidden === 'tanh' ? 1 - out * out : hidden === 'sigmoid' ? out * (1 - out) : slopeOf(hidden, total);
      a[l][j] = masks && l < last ? out * masks[l][j] : out;
    }
  }
}

/** The backward pass of one row, after forwardRow(): its share of the gradients is added straight into `sum`. */
function addRowGradients(network: Network, row: number[], label: number, share: number, masks: number[][] | null, { a, deltas, slopes }: WorkTables, sum: Layer[]): void {
  const layers = network.layers;
  const last = layers.length - 1;
  deltas[last][0] = a[last][0] - label;
  for (let l = last; l >= 0; l--) {
    const input = l === 0 ? row : a[l - 1];
    const layerSum = sum[l];
    const here = deltas[l];
    for (let j = 0; j < here.length; j++) {
      const delta = here[j] * share;
      const weights = layerSum.weights[j];
      for (let i = 0; i < weights.length; i++) weights[i] += delta * input[i];
      layerSum.biases[j] += delta;
    }
    if (l === 0) break;
    const weightsHere = layers[l].weights;
    const before = deltas[l - 1];
    for (let i = 0; i < before.length; i++) {
      let total = 0;
      for (let k = 0; k < here.length; k++) total += weightsHere[k][i] * here[k];
      before[i] = total * slopes[l - 1][i] * (masks ? masks[l - 1][i] : 1);
    }
  }
}

// ---------- Dropout ----------
// During one training step, each hidden neuron is switched off with a chosen chance. The neurons that stay are made
// bigger by the same factor, so that on average the next layer receives as much as before.

/** One random mask for every hidden layer: 0 with the chance `dropout`, else 1 ÷ (1 − dropout). */
export function dropoutMasks(network: Network, dropout: number, rand: () => number): number[][] {
  const kept = dropout > 0 ? 1 / (1 - dropout) : 1;
  return network.layers.slice(0, -1).map((layer) => layer.biases.map(() => (dropout > 0 && rand() < dropout ? 0 : kept)));
}
