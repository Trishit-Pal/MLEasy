import { describe, expect, test, vi } from 'vitest';
import {
  BATCH_SIZES,
  DEEP_LAYERS,
  FRAMES,
  INITIAL,
  STEPS,
  TRAIN_POINTS,
  VALIDATION_POINTS,
  computeRun,
  deepView,
  reduce,
  view,
  type Action,
  type Run,
  type State,
} from '../../src/playgrounds/trainingState';

// every test trains one or more networks for 1,500 steps; on a busy machine that can take longer than the usual limit
vi.setConfig({ testTimeout: 60000 });

function after(...actions: Action[]): State {
  return actions.reduce(reduce, INITIAL);
}
const show = (state: State) => view(state, computeRun(state));
const finite = (v: ReturnType<typeof view>) =>
  [v.trainLoss, v.validationLoss, v.trainAccuracy, v.validationAccuracy, v.weightSize, v.lossTop, v.best.loss, ...v.trainCurve.map((p) => p.y), ...v.validationCurve.map((p) => p.y), ...v.regions.values.flat()].every(Number.isFinite);

describe('the training tricks playground without any trick', () => {
  const run = computeRun(INITIAL);
  const v = view(INITIAL, run);

  test('80 points to train on and 80 held back; the held-back points carry a ring', () => {
    expect(TRAIN_POINTS).toHaveLength(80);
    expect(VALIDATION_POINTS).toHaveLength(80);
    expect(v.points).toHaveLength(160);
    expect(v.points.filter((p) => p.ring)).toHaveLength(80);
    expect(v.points.slice(0, 80).some((p) => p.ring)).toBe(false);
  });

  test('the network learns the training points by heart: the training loss goes to almost 0 while the validation loss rises', () => {
    expect(INITIAL).toMatchObject({ scale: 1, batchSize: 80, weightDecay: 0, dropout: 0, earlyStopping: false });
    expect(v.lastStep).toBe(FRAMES);
    expect(v.trainingStep).toBe(STEPS);
    expect(v.trainLoss).toBeLessThan(0.05);
    expect(v.trainAccuracy).toBeGreaterThanOrEqual(0.97);
    expect(v.validationLoss).toBeGreaterThan(v.best.loss * 1.5);
    expect(v.validationLoss - v.trainLoss).toBeGreaterThan(0.2);
  });

  test('the best step is the one with the lowest validation loss, and it comes early', () => {
    const lowest = Math.min(...run.frames.map((frame) => frame.validationLoss));
    expect(v.best.loss).toBe(lowest);
    expect(run.frames[run.bestIndex].validationLoss).toBe(lowest);
    expect(v.best.step).toBeLessThan(STEPS / 2);
    expect(v.best.step).toBeGreaterThan(0);
    expect(v.message).toBeNull();
  });

  test('the two curves grow with the playback and count training steps', () => {
    const early = view(after({ type: 'setStepIndex', i: 20 }), run);
    expect(early.trainCurve).toHaveLength(21);
    expect(early.validationCurve).toHaveLength(21);
    expect(early.trainCurve.at(-1)!.x).toBe(early.trainingStep);
    expect(early.trainingStep).toBe((20 * STEPS) / FRAMES);
    expect(finite(early)).toBe(true);
  });
});

describe('the tricks', () => {
  test('weight decay keeps the weights smaller and brings the two losses closer together', () => {
    const plain = show(INITIAL);
    const decayed = show(after({ type: 'setWeightDecay', weightDecay: 0.005 }));
    expect(decayed.weightSize).toBeLessThan(plain.weightSize * 0.6);
    expect(decayed.validationLoss - decayed.trainLoss).toBeLessThan((plain.validationLoss - plain.trainLoss) * 0.5);
    expect(decayed.validationLoss).toBeLessThan(plain.validationLoss);
  });

  test('too much weight decay: the network cannot even fit the training points', () => {
    const v = show(after({ type: 'setWeightDecay', weightDecay: 0.05 }));
    expect(v.trainLoss).toBeGreaterThan(0.3);
  });

  test('dropout brings the two losses closer together; a dropout of 0 is exactly the run without it', () => {
    const plain = show(INITIAL);
    const dropped = show(after({ type: 'setDropout', dropout: 0.2 }));
    expect(dropped.validationLoss - dropped.trainLoss).toBeLessThan((plain.validationLoss - plain.trainLoss) * 0.5);
    expect(computeRun(after({ type: 'setDropout', dropout: 0.2 }, { type: 'setDropout', dropout: 0 }))).toEqual(computeRun(INITIAL));
  });

  test('early stopping ends the run when the validation loss has not improved for the chosen number of steps, and keeps the best step', () => {
    const full = computeRun(INITIAL);
    const state = after({ type: 'setEarlyStopping', on: true });
    const run = computeRun(state);
    const v = view(state, run);
    expect(run.stopped).toBe(true);
    expect(run.frames.length).toBeLessThan(full.frames.length);
    expect(run.bestIndex).toBe(full.bestIndex);
    const lastStep = run.frames.at(-1)!.step;
    expect(lastStep - run.frames[run.bestIndex].step).toBeGreaterThanOrEqual(state.patience);
    expect(lastStep - run.frames[run.bestIndex].step).toBeLessThan(state.patience + STEPS / FRAMES);
    expect(v.stepText).toContain('Stopped early');
    expect(v.kept.step).toBe(v.best.step);
    expect(v.kept.validationLoss).toBe(v.best.loss);
    // a longer patience waits longer
    const patient = computeRun(after({ type: 'setEarlyStopping', on: true }, { type: 'setPatience', patience: 600 }));
    expect(patient.frames.length).toBeGreaterThan(run.frames.length);
  });

  test('without early stopping the network of the last step is kept', () => {
    const v = show(INITIAL);
    expect(v.kept.step).toBe(STEPS);
    expect(v.kept.validationLoss).toBe(show(INITIAL).validationLoss);
  });

  test('mini-batches: the run is another one, still learns, and the offered sizes end with "all the points"', () => {
    expect(BATCH_SIZES.at(-1)).toBe(80);
    const batched = show(after({ type: 'setBatchSize', batchSize: 16 }));
    expect(batched.trainLoss).toBeLessThan(0.2);
    expect(batched.trainLoss).not.toBe(show(INITIAL).trainLoss);
    expect(after({ type: 'setBatchSize', batchSize: 7 }).batchSize).toBe(8); // the closest offered size
    expect(after({ type: 'setBatchSize', batchSize: NaN }).batchSize).toBe(80);
    expect(finite(show(after({ type: 'setBatchSize', batchSize: 1 })))).toBe(true);
  });

  test('starting weights of 0: every neuron of a layer stays the same as its neighbours, nothing is learned, and the page says why', () => {
    const v = show(after({ type: 'setScale', scale: 0 }));
    expect(v.trainLoss).toBeCloseTo(Math.log(2), 2);
    expect(v.message?.text).toContain('start at 0');
    expect(finite(v)).toBe(true);
  });

  test('tiny starting weights learn late; big ones start with a high loss', () => {
    const tiny = computeRun(after({ type: 'setScale', scale: 0.01 }));
    expect(tiny.frames[5].loss).toBeGreaterThan(0.6); // still on the flat stretch after 75 steps
    expect(tiny.frames.at(-1)!.loss).toBeLessThan(0.4);
    expect(computeRun(after({ type: 'setScale', scale: 4 })).frames[0].loss).toBeGreaterThan(1);
  });
});

describe('settings and edge cases (Review Focus 1, 2)', () => {
  test('every setting is kept inside its range; every change shows the end of the run again; Reset restores all', () => {
    expect(after({ type: 'setScale', scale: 99 }).scale).toBe(5);
    expect(after({ type: 'setScale', scale: -1 }).scale).toBe(0);
    expect(after({ type: 'setWeightDecay', weightDecay: 9 }).weightDecay).toBe(0.05);
    expect(after({ type: 'setDropout', dropout: 9 }).dropout).toBe(0.5);
    expect(after({ type: 'setLearningRate', learningRate: 99 }).learningRate).toBe(2);
    expect(after({ type: 'setPatience', patience: 1 }).patience).toBe(30);
    for (const value of [NaN, Infinity]) {
      expect(after({ type: 'setScale', scale: value }).scale).toBe(INITIAL.scale);
      expect(after({ type: 'setWeightDecay', weightDecay: value }).weightDecay).toBe(INITIAL.weightDecay);
      expect(after({ type: 'setDropout', dropout: value }).dropout).toBe(INITIAL.dropout);
    }
    expect(after({ type: 'setStepIndex', i: 4 }, { type: 'setDropout', dropout: 0.1 }).stepIndex).toBeGreaterThan(FRAMES);
    expect(after({ type: 'newStart' }).seed).toBe(INITIAL.seed + 1);
    expect(reduce(after({ type: 'newStart' }, { type: 'setScale', scale: 3 }, { type: 'setEarlyStopping', on: true }), { type: 'reset' })).toEqual(INITIAL);
  });

  test('the highest learning rate with single points, and the biggest starting weights: no number is ever not finite', () => {
    for (const actions of [
      [{ type: 'setLearningRate', learningRate: 2 }, { type: 'setBatchSize', batchSize: 1 }],
      [{ type: 'setScale', scale: 5 }, { type: 'setLearningRate', learningRate: 2 }],
      [{ type: 'setScale', scale: 5 }, { type: 'setDropout', dropout: 0.5 }, { type: 'setWeightDecay', weightDecay: 0.05 }],
    ] as Action[][]) {
      const state = after(...actions);
      const run = computeRun(state);
      for (const i of [0, 1, 50, 9999]) expect(finite(view({ ...state, stepIndex: i }, run))).toBe(true);
    }
  });

  test('a run that was cut short because the numbers overflowed keeps its last sane frame and says so', () => {
    const run = computeRun(INITIAL);
    const cut: Run = { ...run, frames: run.frames.slice(0, 3), blewUp: true, bestIndex: 2 };
    const v = view(INITIAL, cut);
    expect(v.lastStep).toBe(2);
    expect(v.message).toEqual({ tone: 'warning', text: 'The steps got too big and the model blew up. Try a smaller learning rate.' });
    expect(finite(v)).toBe(true);
  });
});

describe('the size of the gradient in every layer of a deep network', () => {
  test('nine layers of weights; with the sigmoid the gradient shrinks by many powers of ten on the way back', () => {
    const v = deepView('sigmoid', 1);
    expect(DEEP_LAYERS).toBe(9);
    expect(v.sizes).toHaveLength(9);
    expect(v.sizes[8] / v.sizes[0]).toBeGreaterThan(10000);
    expect(v.curve.map((p) => p.x)).toEqual([1, 2, 3, 4, 5, 6, 7, 8, 9]);
    expect(v.curve[0].y).toBeCloseTo(Math.log10(v.sizes[0]), 9);
    expect(v.verdict).toContain('fades');
  });

  test('with ReLU the starting size decides: tiny gradients for small weights, a healthy size near 1.4, huge ones for big weights', () => {
    const [small, good, big] = [deepView('relu', 0.5), deepView('relu', 1.4), deepView('relu', 3)];
    expect(Math.max(...small.sizes)).toBeLessThan(1e-4);
    expect(Math.max(...big.sizes)).toBeGreaterThan(1);
    expect(good.sizes.every((size) => size > 1e-4 && size < 1)).toBe(true);
    expect(small.verdict).toContain('almost 0');
    expect(big.verdict).toContain('huge');
    expect(good.verdict).toContain('healthy');
  });

  test('a starting size of 0, or one that is not a number: no error, nothing that is not finite', () => {
    for (const scale of [0, NaN, 99]) {
      const v = deepView('tanh', scale);
      expect(v.curve.every((p) => Number.isFinite(p.y))).toBe(true);
      expect(v.sizes.every(Number.isFinite)).toBe(true);
    }
    expect(deepView('relu', 0).verdict).toContain('almost 0');
  });
});
