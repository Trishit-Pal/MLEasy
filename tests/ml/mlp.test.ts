import { describe, expect, test } from 'vitest';
import { activate, backward, createNetwork, deadShare, forward, logLossOf, predictChance, slopeOf, type Activation, type Layer, type Network } from '../../src/ml/mlp';
import { dropoutMasks, meanGradients } from '../../src/ml/mlpGradients';
import { trainNetwork } from '../../src/ml/mlpTraining';
import { sigmoid } from '../../src/ml/logistic';
import { mulberry32 } from '../../src/ml/rng';
import fixture from '../fixtures/neural.json';
import { forwardMasked, maskedGradients } from './mlpOracle';

const flatten = (layers: Layer[]) => layers.flatMap((layer) => [...layer.weights.flat(), ...layer.biases]);
const expectLayers = (ours: Layer[], theirs: Layer[], digits: number) => {
  const [a, b] = [flatten(ours), flatten(theirs)];
  expect(a).toHaveLength(b.length);
  a.forEach((value, i) => expect(value, `number ${i}`).toBeCloseTo(b[i], digits));
};

describe('activation functions and their slopes', () => {
  test('values at 0 and at 2', () => {
    expect(activate('sigmoid', 0)).toBe(0.5);
    expect(activate('sigmoid', 2)).toBeCloseTo(0.880797, 6);
    expect(activate('tanh', 0)).toBe(0);
    expect(activate('tanh', 2)).toBeCloseTo(0.964028, 6);
    expect(activate('relu', 2)).toBe(2);
    expect(activate('relu', -2)).toBe(0);
    expect(activate('step', 2)).toBe(1);
    expect(activate('step', -2)).toBe(0);
  });

  test('slopes: steepest in the middle for sigmoid and tanh, 1 or 0 for ReLU, 0 everywhere for the step', () => {
    expect(slopeOf('sigmoid', 0)).toBe(0.25);
    expect(slopeOf('sigmoid', 6)).toBeLessThan(0.003);
    expect(slopeOf('tanh', 0)).toBe(1);
    expect(slopeOf('relu', 3)).toBe(1);
    expect(slopeOf('relu', -3)).toBe(0);
    expect(slopeOf('relu', 0)).toBe(0);
    expect(slopeOf('step', 1)).toBe(0);
  });

  test('very large inputs give no NaN', () => {
    for (const kind of ['sigmoid', 'tanh', 'relu', 'step'] as Activation[]) {
      for (const z of [-1e9, 1e9, -800, 800]) expect(Number.isFinite(activate(kind, z)) && Number.isFinite(slopeOf(kind, z))).toBe(true);
    }
  });
});

describe('one example by hand: a network with 2 inputs, 2 hidden neurons (ReLU) and 1 output', () => {
  const network: Network = {
    hidden: 'relu',
    layers: [
      { weights: [[1, -1], [0.5, 0.5]], biases: [0, -1] },
      { weights: [[1, -2]], biases: [0.5] },
    ],
  };
  const x = [2, 1];

  test('forward: sums 1 and 0.5 in the hidden layer, then 1·1 − 2·0.5 + 0.5 = 0.5, and a chance of 0.622', () => {
    const { z, a } = forward(network, x);
    expect(a[0]).toEqual([2, 1]);
    expect(z[0]).toEqual([1, 0.5]);
    expect(a[1]).toEqual([1, 0.5]);
    expect(z[1]).toEqual([0.5]);
    expect(a[2][0]).toBeCloseTo(0.622459, 6);
    expect(predictChance(network, x)).toBe(a[2][0]);
  });

  test('the loss for the right answer 1 is −ln(0.622) = 0.474', () => {
    expect(logLossOf(network, [x], [1])).toBeCloseTo(0.474077, 6);
  });

  test('backward: the error signal of the output is chance − answer; it is handed back through the weights', () => {
    const { deltas, gradients } = backward(network, x, 1);
    expect(deltas[1][0]).toBeCloseTo(-0.377541, 6);
    expect(deltas[0][0]).toBeCloseTo(-0.377541, 6); // 1 × (−0.3775) × slope 1
    expect(deltas[0][1]).toBeCloseTo(0.755081, 6); // −2 × (−0.3775) × slope 1
    expect(gradients[1].weights[0][0]).toBeCloseTo(-0.377541, 6); // error signal × what came in (1)
    expect(gradients[1].weights[0][1]).toBeCloseTo(-0.18877, 5); // error signal × what came in (0.5)
    expect(gradients[1].biases[0]).toBeCloseTo(-0.377541, 6);
    expect(gradients[0].weights[0][0]).toBeCloseTo(-0.755081, 6); // −0.3775 × input 2
    expect(gradients[0].weights[0][1]).toBeCloseTo(-0.377541, 6);
    expect(gradients[0].weights[1][0]).toBeCloseTo(1.510163, 6);
    expect(gradients[0].weights[1][1]).toBeCloseTo(0.755081, 6);
  });
});

describe('agrees with PyTorch', () => {
  test.each(fixture.networks)('layers $sizes with $hidden: values, loss and every gradient', (expected) => {
    const network: Network = { hidden: expected.hidden as Activation, layers: expected.layers };
    const { z, a } = forward(network, expected.rows[0]);
    z.forEach((layer, l) => layer.forEach((value, j) => expect(value).toBeCloseTo(expected.firstRow.z[l][j], 10)));
    a.forEach((layer, l) => layer.forEach((value, j) => expect(value).toBeCloseTo(expected.firstRow.a[l][j], 10)));
    expected.rows.forEach((row, i) => expect(predictChance(network, row)).toBeCloseTo(expected.chances[i], 10));
    expect(logLossOf(network, expected.rows, expected.labels)).toBeCloseTo(expected.loss, 10);
    expectLayers(meanGradients(network, expected.rows, expected.labels), expected.meanGradients, 9);
    expectLayers(meanGradients(network, expected.rows, expected.labels, 0.1), expected.meanGradientsWithDecay, 9);
    expectLayers(backward(network, expected.rows[0], expected.labels[0]).gradients, expected.firstRowGradients, 9);
  });

  test.each(fixture.networks)('layers $sizes with $hidden: 20 plain steps of gradient descent end at the same weights', (expected) => {
    const network: Network = { hidden: expected.hidden as Activation, layers: expected.layers };
    const run = trainNetwork(network, expected.rows, expected.labels, { learningRate: 0.5, steps: 20, seed: 1 });
    const end = run.frames.at(-1)!;
    expect(end.step).toBe(20);
    expectLayers(end.network.layers, expected.after20Steps.layers, 8);
    expect(end.loss).toBeCloseTo(expected.after20Steps.loss, 8);
    expect(run.blewUp).toBe(false);
  });
});

describe('the gradient is the slope of the loss', () => {
  test('nudging any single weight a little changes the loss by gradient × nudge', () => {
    const network = createNetwork([2, 4, 3, 1], 'tanh', 7);
    const rows = [[0.3, -1.2], [1.1, 0.4], [-0.7, 0.9]];
    const labels = [1, 0, 1];
    const gradients = meanGradients(network, rows, labels);
    const nudge = 1e-6;
    network.layers.forEach((layer, l) => {
      layer.weights.forEach((row, j) => {
        row.forEach((_, i) => {
          const copy: Network = JSON.parse(JSON.stringify(network));
          copy.layers[l].weights[j][i] += nudge;
          const slope = (logLossOf(copy, rows, labels) - logLossOf(network, rows, labels)) / nudge;
          expect(gradients[l].weights[j][i]).toBeCloseTo(slope, 4);
        });
      });
    });
  });
});

describe('making and training a network', () => {
  const rows = fixture.networks[0].rows;
  const labels = fixture.networks[0].labels;

  test('a new network has the asked sizes, small random weights and biases of 0; the same seed gives the same network', () => {
    const network = createNetwork([2, 5, 3, 1], 'relu', 3);
    expect(network.layers.map((layer) => [layer.weights.length, layer.weights[0].length])).toEqual([[5, 2], [3, 5], [1, 3]]);
    expect(network.layers.every((layer) => layer.biases.every((bias) => bias === 0))).toBe(true);
    expect(createNetwork([2, 5, 3, 1], 'relu', 3)).toEqual(network);
    expect(createNetwork([2, 5, 3, 1], 'relu', 4)).not.toEqual(network);
    expect(flatten(createNetwork([2, 5, 1], 'relu', 3, 0).layers).every((value) => value === 0)).toBe(true);
    const big = flatten(createNetwork([2, 8, 1], 'relu', 3, 10).layers).map(Math.abs);
    const small = flatten(createNetwork([2, 8, 1], 'relu', 3, 1).layers).map(Math.abs);
    expect(Math.max(...big)).toBeCloseTo(10 * Math.max(...small), 9);
  });

  test('training lowers the loss, keeps the starting network untouched, and gives one frame for the start and one for every kept step', () => {
    const start = createNetwork([2, 4, 1], 'tanh', 1);
    const before = JSON.stringify(start);
    const run = trainNetwork(start, rows, labels, { learningRate: 0.5, steps: 100, seed: 1, keepEvery: 10 });
    expect(JSON.stringify(start)).toBe(before);
    expect(run.frames.map((frame) => frame.step)).toEqual([0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]);
    expect(run.frames.at(-1)!.loss).toBeLessThan(run.frames[0].loss * 0.5);
    expect(run.frames[0].network).toEqual(start);
    expect(run.frames[1].network).not.toBe(run.frames[2].network);
  });

  test('a batch as big as the data is plain gradient descent; smaller batches still learn, and the same seed repeats the run', () => {
    const start = createNetwork([2, 4, 1], 'tanh', 1);
    const full = trainNetwork(start, rows, labels, { learningRate: 0.5, steps: 30, seed: 1 });
    const sameSize = trainNetwork(start, rows, labels, { learningRate: 0.5, steps: 30, seed: 1, batchSize: rows.length });
    expectLayers(sameSize.frames.at(-1)!.network.layers, full.frames.at(-1)!.network.layers, 12);
    const small = trainNetwork(start, rows, labels, { learningRate: 0.3, steps: 300, seed: 1, batchSize: 2 });
    expect(small.frames.at(-1)!.loss).toBeLessThan(small.frames[0].loss * 0.6);
    expect(trainNetwork(start, rows, labels, { learningRate: 0.3, steps: 300, seed: 1, batchSize: 2 })).toEqual(small);
    expect(trainNetwork(start, rows, labels, { learningRate: 0.3, steps: 300, seed: 2, batchSize: 2 })).not.toEqual(small);
  });

  test('weight decay keeps the weights smaller', () => {
    const start = createNetwork([2, 6, 1], 'tanh', 1);
    const size = (network: Network) => network.layers.reduce((sum, layer) => sum + layer.weights.flat().reduce((inner, w) => inner + w * w, 0), 0);
    const plain = trainNetwork(start, rows, labels, { learningRate: 0.5, steps: 400, seed: 1 });
    const decayed = trainNetwork(start, rows, labels, { learningRate: 0.5, steps: 400, seed: 1, weightDecay: 0.05 });
    expect(size(decayed.frames.at(-1)!.network)).toBeLessThan(size(plain.frames.at(-1)!.network) * 0.7);
  });
});

describe('when things go wrong (Review Focus 1, 2, 3)', () => {
  const rows = fixture.networks[0].rows;
  const labels = fixture.networks[0].labels;

  test('a learning rate that is far too high: the run stops, says so, and every kept frame is still made of finite numbers', () => {
    const run = trainNetwork(createNetwork([2, 4, 1], 'relu', 1), rows, labels, { learningRate: 1e200, steps: 50, seed: 1 });
    expect(run.blewUp).toBe(true);
    expect(run.frames.length).toBeLessThan(51);
    for (const frame of run.frames) {
      expect(Number.isFinite(frame.loss)).toBe(true);
      expect(flatten(frame.network.layers).every(Number.isFinite)).toBe(true);
    }
  });

  test('a dead network: every ReLU neuron gives 0 for every row, so nothing can be learned', () => {
    const dead: Network = { hidden: 'relu', layers: [{ weights: [[0, 0], [0, 0]], biases: [-1, -2] }, { weights: [[1, 1]], biases: [0] }] };
    expect(deadShare(dead, rows)).toBe(1);
    const run = trainNetwork(dead, rows, labels, { learningRate: 0.5, steps: 20, seed: 1 });
    expect(run.frames.at(-1)!.network.layers[0]).toEqual(dead.layers[0]); // the hidden layer never moves
    expect(deadShare(createNetwork([2, 6, 1], 'relu', 1), rows)).toBeLessThan(1);
    expect(deadShare(createNetwork([2, 6, 1], 'tanh', 1), rows)).toBe(0); // only ReLU neurons can die
    expect(deadShare(dead, [])).toBe(0);
  });

  test('a chance of exactly 0 or 1 for the wrong answer gives a big but finite loss', () => {
    const sure: Network = { hidden: 'tanh', layers: [{ weights: [[1000, 0]], biases: [0] }, { weights: [[1000]], biases: [0] }] };
    expect(predictChance(sure, [5, 0])).toBe(1);
    const loss = logLossOf(sure, [[5, 0]], [0]);
    expect(Number.isFinite(loss)).toBe(true);
    expect(loss).toBeGreaterThan(20);
  });

  test('rows of one class only, one row, or no rows at all: finite numbers and no crash', () => {
    const network = createNetwork([2, 3, 1], 'sigmoid', 1);
    expect(Number.isFinite(logLossOf(network, rows, rows.map(() => 1)))).toBe(true);
    expect(trainNetwork(network, rows.slice(0, 1), [1], { learningRate: 0.5, steps: 5, seed: 1 }).frames).toHaveLength(6);
    expect(logLossOf(network, [], [])).toBe(0);
    expect(flatten(meanGradients(network, [], [])).every((value) => value === 0)).toBe(true);
    expect(trainNetwork(network, [], [], { learningRate: 0.5, steps: 5, seed: 1 }).frames).toHaveLength(1);
  });

  test('settings that are not numbers are brought back: no steps, or the plain defaults', () => {
    const network = createNetwork([2, 3, 1], 'tanh', 1);
    expect(trainNetwork(network, rows, labels, { learningRate: 0.5, steps: NaN, seed: 1 }).frames).toHaveLength(1);
    expect(trainNetwork(network, rows, labels, { learningRate: NaN, steps: 5, seed: 1 }).frames.at(-1)!.network).toEqual(network);
    expect(trainNetwork(network, rows, labels, { learningRate: 0.5, steps: 5, seed: 1, batchSize: 0 }).frames).toHaveLength(6);
  });
});

describe('for the lesson on networks of several layers', () => {
  test('"identity" is no activation at all: the sum goes on unchanged, with a slope of 1', () => {
    expect(activate('identity', -2.5)).toBe(-2.5);
    expect(slopeOf('identity', 7)).toBe(1);
  });

  test('without an activation function the layers collapse: the output sum is one straight-line formula of the inputs', () => {
    const network = createNetwork([2, 6, 5, 1], 'identity', 3);
    const sumAt = (x: number[]) => forward(network, x).z.at(-1)![0];
    const [u, v] = [[1.3, -0.4], [-2.1, 0.9]];
    // for a straight-line formula f: f(u + v) = f(u) + f(v) - f(0)
    expect(sumAt([u[0] + v[0], u[1] + v[1]])).toBeCloseTo(sumAt(u) + sumAt(v) - sumAt([0, 0]), 10);
    const bent = createNetwork([2, 6, 5, 1], 'tanh', 3);
    const bentAt = (x: number[]) => forward(bent, x).z.at(-1)![0];
    expect(Math.abs(bentAt([u[0] + v[0], u[1] + v[1]]) - (bentAt(u) + bentAt(v) - bentAt([0, 0])))).toBeGreaterThan(0.01);
  });

  test('the worked example of the lesson: 2·x₁ + x₂ and x₁ − x₂ + 1, combined as h₁ − 2·h₂ + 3, is the single line 3·x₂ + 1', () => {
    const network: Network = { hidden: 'identity', layers: [{ weights: [[2, 1], [1, -1]], biases: [0, 1] }, { weights: [[1, -2]], biases: [3] }] };
    for (const [x1, x2] of [[0, 0], [1, 2], [-3, 0.5], [10, -4]]) expect(forward(network, [x1, x2]).z[1][0]).toBeCloseTo(3 * x2 + 1, 10);
  });

  test('two hidden step neurons with hand-set weights solve the four corners (XOR), which one neuron cannot', () => {
    // h1 = "at least one input is 1", h2 = "both inputs are 1"; the output says yes for h1 without h2
    const network: Network = { hidden: 'step', layers: [{ weights: [[1, 1], [1, 1]], biases: [-0.5, -1.5] }, { weights: [[1, -1]], biases: [-0.5] }] };
    const corners = [[0, 0], [0, 1], [1, 0], [1, 1]];
    expect(corners.map((x) => forward(network, x).a[1])).toEqual([[0, 0], [1, 0], [1, 0], [1, 1]]);
    expect(corners.map((x) => forward(network, x).z[1][0])).toEqual([-0.5, 0.5, 0.5, -0.5]);
    expect(corners.map((x) => (predictChance(network, x) >= 0.5 ? 1 : 0))).toEqual([0, 1, 1, 0]);
  });

  test('keeping only every 10th step changes nothing in the steps that are kept', () => {
    const rows = fixture.networks[0].rows;
    const labels = fixture.networks[0].labels;
    const start = createNetwork([2, 4, 1], 'tanh', 1);
    const all = trainNetwork(start, rows, labels, { learningRate: 0.5, steps: 45, seed: 1 });
    const some = trainNetwork(start, rows, labels, { learningRate: 0.5, steps: 45, seed: 1, keepEvery: 10 });
    expect(some.frames.map((frame) => frame.step)).toEqual([0, 10, 20, 30, 40, 45]);
    for (const frame of some.frames) expect(frame).toEqual(all.frames[frame.step]);
  });
});

describe('dropout: some hidden neurons are switched off during a training step', () => {
  const network = createNetwork([2, 5, 4, 1], 'tanh', 5);
  const x = [0.7, -1.1];

  test('masks of 1 change nothing: the same values and the same gradients as without dropout', () => {
    const ones = [new Array(5).fill(1), new Array(4).fill(1)];
    expect(forwardMasked(network, x, ones)).toEqual(forward(network, x));
    expectLayers(maskedGradients(network, x, 1, ones), backward(network, x, 1).gradients, 12);
  });

  test('a neuron with mask 0 sends nothing on, and its weights get a gradient of 0', () => {
    const masks = [[1, 0, 1, 1, 1], [1, 1, 1, 1]];
    const { a } = forwardMasked(network, x, masks);
    expect(a[1][1]).toBe(0);
    const gradients = maskedGradients(network, x, 1, masks);
    expect(gradients[0].weights[1]).toEqual([0, 0]);
    expect(gradients[0].biases[1]).toBe(0);
    expect(gradients[1].weights.every((row) => row[1] === 0)).toBe(true); // nothing came in through the lines from that neuron
  });

  test('with masks, the gradient is still the slope of the loss of the masked network', () => {
    const masks = [[2, 0, 2, 0, 2], [0, 2, 2, 2]];
    const lossOf = (net: Network) => {
      const chance = forwardMasked(net, x, masks).a.at(-1)![0];
      return -Math.log(chance);
    };
    const gradients = maskedGradients(network, x, 1, masks);
    const nudge = 1e-6;
    network.layers.forEach((layer, l) => {
      layer.weights.forEach((row, j) => {
        row.forEach((_, i) => {
          const copy: Network = JSON.parse(JSON.stringify(network));
          copy.layers[l].weights[j][i] += nudge;
          expect(gradients[l].weights[j][i]).toBeCloseTo((lossOf(copy) - lossOf(network)) / nudge, 4);
        });
      });
    });
  });

  test('random masks: one for every hidden layer, each neuron is off with the chosen chance, and the kept ones are made bigger', () => {
    const rand = mulberry32(3);
    const masks = Array.from({ length: 400 }, () => dropoutMasks(network, 0.25, rand));
    expect(masks[0].map((mask) => mask.length)).toEqual([5, 4]);
    const all = masks.flat(2);
    expect(new Set(all)).toEqual(new Set([0, 1 / 0.75]));
    expect(all.filter((value) => value === 0).length / all.length).toBeGreaterThan(0.21);
    expect(all.filter((value) => value === 0).length / all.length).toBeLessThan(0.29);
    expect(all.reduce((sum, value) => sum + value, 0) / all.length).toBeCloseTo(1, 1); // on average nothing is lost
    expect(dropoutMasks(network, 0, rand).flat().every((value) => value === 1)).toBe(true);
  });

  test('training: a dropout of 0 is exactly the run without dropout; with dropout the run is another one, repeats with the same seed, and stays finite', () => {
    const rows = fixture.networks[0].rows;
    const labels = fixture.networks[0].labels;
    const start = createNetwork([2, 6, 1], 'tanh', 1);
    const plain = trainNetwork(start, rows, labels, { learningRate: 0.5, steps: 60, seed: 1 });
    expect(trainNetwork(start, rows, labels, { learningRate: 0.5, steps: 60, seed: 1, dropout: 0 })).toEqual(plain);
    const dropped = trainNetwork(start, rows, labels, { learningRate: 0.5, steps: 60, seed: 1, dropout: 0.5 });
    expect(dropped).not.toEqual(plain);
    expect(trainNetwork(start, rows, labels, { learningRate: 0.5, steps: 60, seed: 1, dropout: 0.5 })).toEqual(dropped);
    expect(dropped.frames.every((frame) => Number.isFinite(frame.loss))).toBe(true);
    expect(dropped.frames.at(-1)!.loss).toBeLessThan(dropped.frames[0].loss);
    // a share that is not a number, or that would switch off everything, is brought back into 0 … 0.9
    expect(trainNetwork(start, rows, labels, { learningRate: 0.5, steps: 5, seed: 1, dropout: NaN })).toEqual(trainNetwork(start, rows, labels, { learningRate: 0.5, steps: 5, seed: 1 }));
    expect(trainNetwork(start, rows, labels, { learningRate: 0.5, steps: 20, seed: 1, dropout: 5 }).frames.every((frame) => Number.isFinite(frame.loss))).toBe(true);
  });
});

describe('dropout inside training uses the same masked gradients', () => {
  test('one step on one row equals: start − learning rate × the masked gradient for the masks of that step', () => {
    const start = createNetwork([2, 5, 4, 1], 'tanh', 9);
    const row = [0.4, -0.9];
    const seed = 3;
    const run = trainNetwork(start, [row], [1], { learningRate: 0.2, steps: 1, seed, dropout: 0.4 });
    const masks = dropoutMasks(start, 0.4, mulberry32(seed + 7919)); // the masks that the first step draws
    expect(masks.flat().some((value) => value === 0)).toBe(true);
    const gradients = maskedGradients(start, row, 1, masks);
    const expected = start.layers.map((layer, l) => ({
      weights: layer.weights.map((weights, j) => weights.map((weight, i) => weight - 0.2 * gradients[l].weights[j][i])),
      biases: layer.biases.map((bias, j) => bias - 0.2 * gradients[l].biases[j]),
    }));
    expectLayers(run.frames[1].network.layers, expected, 12);
  });
});

describe('the sigmoid of the network is the one of logistic regression', () => {
  // the one-line form mlp.ts had before it took the sigmoid from logistic.ts
  const oneLine = (z: number) => (z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z)));
  const inputs = [...Array.from({ length: Math.floor(100 / 0.37) + 1 }, (_, i) => -50 + i * 0.37), 0, -0, 745, -745, 1000, -1000];

  test('both forms give exactly the same number (Object.is) for every input, also far out and at -0', () => {
    for (const z of inputs) {
      expect(Object.is(sigmoid(z), oneLine(z)), `z = ${z}`).toBe(true);
      expect(Object.is(activate('sigmoid', z), oneLine(z)), `z = ${z}`).toBe(true);
    }
  });
});
