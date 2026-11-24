// Gradient descent for the small neural network of mlp.ts, with small batches, weight decay and dropout.
// Every kept step holds its own copy of the network, so that a run can be played back.
// Tested in tests/ml/mlp.test.ts.

import { logLossOf, type Layer, type Network } from './mlp';
import { dropoutMasks, meanGradients } from './mlpGradients';
import { mulberry32 } from './rng';
import { shuffledIndexes } from './split';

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
  const batchOf = batches(rows, labels, batchSize, options.seed);

  let network = start;
  for (let step = 1; step <= steps; step++) {
    const batch = batchOf(step);
    const maskOf = dropout > 0 ? () => dropoutMasks(network, dropout, maskRandom) : null;
    const next = descend(network, meanGradients(network, batch.rows, batch.labels, options.weightDecay ?? 0, maskOf), learningRate);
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

/**
 * The rows of each step, asked for step after step: all of them, or the next `batchSize` rows of a shuffled order.
 * When one pass over the data is finished, the order is shuffled again for the next pass.
 */
function batches(rows: number[][], labels: number[], batchSize: number, seed: number): (step: number) => { rows: number[][]; labels: number[] } {
  let order = shuffledIndexes(rows.length, seed);
  let cursor = 0;
  return (step) => {
    if (batchSize >= rows.length) return { rows, labels };
    if (cursor + batchSize > order.length) {
      order = shuffledIndexes(rows.length, seed + step);
      cursor = 0;
    }
    const chosen = order.slice(cursor, cursor + batchSize);
    cursor += batchSize;
    return { rows: chosen.map((i) => rows[i]), labels: chosen.map((i) => labels[i]) };
  };
}

/** One step downhill: every weight and bias minus the learning rate times its gradient. */
function descend(network: Network, gradients: Layer[], learningRate: number): Network {
  return {
    hidden: network.hidden,
    layers: network.layers.map((layer, l) => ({
      weights: layer.weights.map((row, j) => row.map((weight, i) => weight - learningRate * gradients[l].weights[j][i])),
      biases: layer.biases.map((bias, j) => bias - learningRate * gradients[l].biases[j]),
    })),
  };
}
