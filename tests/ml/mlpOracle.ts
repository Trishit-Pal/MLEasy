// The slow, obvious version of dropout for one example, written like forward() and backward() in src/ml/mlp.ts.
// Only the tests use it: the fast dropout path of meanGradients (src/ml/mlpGradients.ts) is checked against it.

import { activate, slopeOf, type Layer, type Network } from '../../src/ml/mlp';

/** Adding 0 turns a minus zero (for example a negative signal times a mask of 0) into a plain 0, as toEqual wants. */
const withoutMinusZero = (value: number) => value + 0;

/** The forward pass with masks: masks[l][j] multiplies the output of hidden neuron j of layer l (0 = switched off). */
export function forwardMasked(network: Network, x: number[], masks: number[][]): { z: number[][]; a: number[][] } {
  const z: number[][] = [];
  const a: number[][] = [x];
  const last = network.layers.length - 1;
  network.layers.forEach((layer, l) => {
    const input = a[l];
    const sums = layer.weights.map((row, j) => row.reduce((sum, weight, i) => sum + weight * input[i], layer.biases[j]));
    z.push(sums);
    a.push(sums.map((sum, j) => activate(l === last ? 'sigmoid' : network.hidden, sum) * (l < last ? masks[l][j] : 1)));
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
    deltas[l] = z[l].map((sum, j) => withoutMinusZero(next.weights.reduce((total, row, k) => total + row[j] * deltas[l + 1][k], 0) * slopeOf(network.hidden, sum) * masks[l][j]));
  }
  return network.layers.map((_, l) => ({ weights: deltas[l].map((delta) => a[l].map((input) => withoutMinusZero(delta * input))), biases: deltas[l].slice() }));
}
