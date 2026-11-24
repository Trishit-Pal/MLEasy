// State and drawing data for the lesson on training tricks, part 2: the size of the gradient in every layer of a deeper
// network, for different starting weights.

import { clamp, type Domain } from '../components/plot/geometry';
import type { Point } from '../ml/linearRegression';
import { createNetwork, type Activation } from '../ml/mlp';
import { meanGradients } from '../ml/mlpGradients';
import { TRAIN_LABELS, TRAIN_ROWS } from './trainingState';

/** Eight hidden layers of 16 neurons and the output neuron: nine layers of weights. */
export const DEEP_SIZES = [2, 16, 16, 16, 16, 16, 16, 16, 16, 1];
export const DEEP_LAYERS = DEEP_SIZES.length - 1;
export const DEEP_SCALE_RANGE: Domain = [0.1, 3];
export type DeepActivation = 'relu' | 'tanh' | 'sigmoid';
/** Sizes below this are drawn at the bottom of the graph (the power of ten of "nothing"). */
const SMALLEST_POWER = -14;

export type View = {
  scale: number;
  /** the mean size of the gradient of the weights of each layer, from the layer next to the inputs (1) to the output (9) */
  sizes: number[];
  /** x = layer, y = the power of ten of that size (−3 stands for 0.001) */
  curve: Point[];
  verdict: string;
};

const deepCache = new Map<string, number[]>();

export function view(activation: DeepActivation, scaleInput: number): View {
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
