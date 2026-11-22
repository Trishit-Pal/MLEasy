import { describe, expect, test } from 'vitest';
import { CLASS_DATASETS } from '../../src/ml/classData';
import { forward, type Network } from '../../src/ml/mlp';
import {
  ACTIVATION_DOMAIN,
  FRAMES,
  INITIAL,
  SURFACE_GRID,
  activationView,
  chanceAt,
  computeRun,
  reduce,
  view,
  type Action,
  type Run,
  type State,
} from '../../src/playgrounds/networkState';

function after(...actions: Action[]): State {
  return actions.reduce(reduce, INITIAL);
}
const show = (state: State) => view(state, computeRun(state));
const pick = (dataset: 'moons' | 'circles' | 'xor' | 'blobs' | 'overlap'): Action => ({ type: 'data', action: { type: 'setDataset', dataset } });

describe('the network playground', () => {
  test('starts on the two half moons with one hidden layer of 4 tanh neurons, and shows the finished training', () => {
    const v = show(INITIAL);
    expect(INITIAL).toMatchObject({ layers: 1, neurons: 4, activation: 'tanh', learningRate: 1, steps: 1000 });
    expect(INITIAL.data.dataset).toBe('moons');
    expect(v.sizes).toEqual([2, 4, 1]);
    expect(v.lastStep).toBe(FRAMES);
    expect(v.step).toBe(FRAMES);
    expect(v.trainingStep).toBe(1000);
    expect(v.accuracy).toBe(1);
    expect(v.loss!).toBeLessThan(0.05);
    expect(v.message).toBeNull();
  });

  test('at the start the weights are random: the loss is near 0.7 and many points are on the wrong side', () => {
    const v = show(after({ type: 'setStepIndex', i: 0 }));
    expect(v.trainingStep).toBe(0);
    expect(v.loss!).toBeGreaterThan(0.5);
    expect(v.accuracy!).toBeLessThan(0.9);
    expect(v.stepText).toContain('Start');
    expect(v.lossCurve).toHaveLength(1);
  });

  test('the regions and the 3D surface show the chance that the shown network gives', () => {
    const state = after({ type: 'setStepIndex', i: 40 });
    const run = computeRun(state)!;
    const v = view(state, run);
    const cells = v.regions!.values.length;
    const middle = (index: number) => (10 * (index + 0.5)) / cells;
    for (const [row, column] of [[3, 3], [40, 40], [70, 12], [12, 70]]) {
      expect(v.regions!.values[row][column]).toBe(chanceAt(run, v.network!, { x: middle(column), y: middle(row) }) >= 0.5 ? 1 : 0);
    }
    expect(v.surface.z).toHaveLength(SURFACE_GRID);
    expect(v.surface.z.flat().every((chance) => chance >= 0 && chance <= 1)).toBe(true);
    expect(v.surface.z[5][7]).toBeCloseTo(chanceAt(run, v.network!, { x: v.surface.x[7], y: v.surface.y[5] }), 12);
    expect(v.surface.points.map((p) => p.z)).toEqual(CLASS_DATASETS.moons.points.map((p) => p.label));
  });

  test('the loss curve grows with the playback, and its x axis counts training steps', () => {
    const v = show(after({ type: 'setStepIndex', i: 30 }));
    expect(v.lossCurve).toHaveLength(31);
    expect(v.lossCurve.at(-1)).toEqual({ x: 300, y: v.loss });
    expect(v.trainingStep).toBe(300);
    expect(v.lossTop).toBeGreaterThanOrEqual(1);
  });

  test('one hidden neuron draws one line and cannot separate the moons; four neurons can', () => {
    const one = show(after({ type: 'setNeurons', neurons: 1 }));
    expect(one.accuracy!).toBeLessThan(0.9);
    expect(show(INITIAL).accuracy!).toBeGreaterThanOrEqual(0.95);
    expect(show(after(pick('circles'))).accuracy!).toBeGreaterThanOrEqual(0.95);
    expect(show(after(pick('xor'))).accuracy!).toBeGreaterThanOrEqual(0.95);
    expect(show(after(pick('circles'), { type: 'setNeurons', neurons: 1 })).accuracy!).toBeLessThan(0.8);
  });

  test('without an activation function the border is one straight line, however big the network is, and the page says so', () => {
    const state = after({ type: 'setActivation', activation: 'identity' }, { type: 'setLayers', layers: 2 }, { type: 'setNeurons', neurons: 8 });
    const v = show(state);
    expect(v.sizes).toEqual([2, 8, 8, 1]);
    expect(v.accuracy!).toBeLessThan(0.9);
    expect(v.message?.text).toContain('one straight line');
    const sumAt = (x: number[]) => forward(v.network!, x).z.at(-1)![0];
    expect(sumAt([1.5, -0.5])).toBeCloseTo(sumAt([1, 1]) + sumAt([0.5, -1.5]) - sumAt([0, 0]), 9);
  });

  test('the settings are kept inside their ranges, and every change shows the finished training again', () => {
    expect(after({ type: 'setNeurons', neurons: 99 }).neurons).toBe(8);
    expect(after({ type: 'setNeurons', neurons: 0 }).neurons).toBe(1);
    expect(after({ type: 'setNeurons', neurons: 2.6 }).neurons).toBe(3);
    expect(after({ type: 'setLayers', layers: 7 }).layers).toBe(2);
    expect(after({ type: 'setLayers', layers: NaN }).layers).toBe(1);
    expect(after({ type: 'setLearningRate', learningRate: 99 }).learningRate).toBe(3);
    expect(after({ type: 'setLearningRate', learningRate: NaN }).learningRate).toBe(1);
    expect(after({ type: 'setSteps', steps: 5 }).steps).toBe(100);
    expect(after({ type: 'setSteps', steps: 1234 }).steps).toBe(1200);
    for (const action of [{ type: 'setNeurons', neurons: 3 }, { type: 'setActivation', activation: 'relu' }, { type: 'newStart' }, pick('xor')] as Action[]) {
      const v = show(after({ type: 'setStepIndex', i: 5 }, action));
      expect(v.step).toBe(v.lastStep);
    }
    expect(show(after({ type: 'setStepIndex', i: 99999 })).step).toBe(FRAMES);
    expect(show(after({ type: 'setSteps', steps: 300 })).trainingStep).toBe(300);
  });

  test('a new random start gives other weights, and the moons are still learned; Reset restores everything', () => {
    const other = after({ type: 'newStart' });
    expect(other.seed).toBe(2);
    const [a, b] = [show(INITIAL), show(other)];
    expect(b.network!.layers[0].weights).not.toEqual(a.network!.layers[0].weights);
    expect(b.accuracy!).toBeGreaterThanOrEqual(0.95);
    expect(reduce(after({ type: 'newStart' }, { type: 'setNeurons', neurons: 7 }, { type: 'setStepIndex', i: 3 }), { type: 'reset' })).toEqual(INITIAL);
  });

  test('ReLU neurons that give 0 for every point are counted', () => {
    const v = show(after({ type: 'setActivation', activation: 'relu' }, { type: 'setNeurons', neurons: 8 }));
    expect(v.deadNeurons).not.toBeNull();
    expect(v.deadNeurons!.total).toBe(8);
    expect(v.deadNeurons!.dead).toBeGreaterThanOrEqual(0);
    expect(show(INITIAL).deadNeurons).toBeNull(); // only ReLU neurons can die
  });
});

describe('when training goes wrong (Review Focus 1, 2, 3)', () => {
  const scale = computeRun(INITIAL)!.scale;
  const withRun = (state: State, run: Run) => view(state, run);
  const finite = (v: ReturnType<typeof view>) =>
    [v.loss ?? 0, v.accuracy ?? 0, v.lossTop, ...v.lossCurve.map((p) => p.y), ...v.surface.z.flat(), ...(v.regions?.values.flat() ?? [])].every(Number.isFinite);

  test('a dead network: every ReLU neuron gives 0 for every point, and the page says what happened', () => {
    const dead: Network = { hidden: 'relu', layers: [{ weights: [[0, 0], [0, 0]], biases: [-1, -2] }, { weights: [[1, 1]], biases: [0] }] };
    const state = after({ type: 'setActivation', activation: 'relu' }, { type: 'setNeurons', neurons: 2 });
    const v = withRun(state, { frames: [{ step: 0, network: dead, loss: 0.693 }, { step: 10, network: dead, loss: 0.693 }], blewUp: false, scale });
    expect(v.deadNeurons).toEqual({ dead: 2, total: 2 });
    expect(v.message?.text).toContain('Every ReLU neuron gives 0');
    expect(finite(v)).toBe(true);
  });

  test('a run that was cut short because the numbers overflowed: the last sane picture stays, with a message', () => {
    const run = computeRun(INITIAL)!;
    const v = withRun(INITIAL, { ...run, frames: run.frames.slice(0, 4), blewUp: true });
    expect(v.lastStep).toBe(3);
    expect(v.message).toEqual({ tone: 'warning', text: 'The steps got too big and the model blew up. Try a smaller learning rate.' });
    expect(finite(v)).toBe(true);
  });

  test('a loss that has hardly fallen after all the steps is named', () => {
    const run = computeRun(INITIAL)!;
    const stuck = { ...run, frames: run.frames.map((frame) => ({ ...frame, network: run.frames[0].network, loss: run.frames[0].loss })) };
    expect(withRun(INITIAL, stuck).message?.text).toContain('hardly fallen');
    expect(withRun(after({ type: 'setStepIndex', i: 2 }), stuck).message).toBeNull(); // only said at the end of the run
  });

  test('one group only, three groups, or no usable data: no training, a message, and nothing that is not a number', () => {
    const names = ['a', 'b', 'c'] as [string, string, string];
    const one = after({ type: 'data', action: { type: 'setCsv', csv: { points: [{ x: 1, y: 1, label: 0 }, { x: 2, y: 3, label: 0 }], names, classNames: ['only'] } } });
    expect(computeRun(one)).toBeNull();
    expect(show(one).message?.text).toContain('two groups');
    expect(show(one).network).toBeNull();
    expect(finite(show(one))).toBe(true);
    const three = after({ type: 'data', action: { type: 'setCsv', csv: { points: CLASS_DATASETS.three.points, names, classNames: ['x', 'y', 'z'] } } });
    expect(show(three).message?.text).toContain('exactly two groups');
    expect(show(three).regions).toBeNull();
  });

  test('two points at the same place with different groups: the loss stays at ln 2, half of the points are right', () => {
    const names = ['a', 'b', 'c'] as [string, string, string];
    const state = after({ type: 'data', action: { type: 'setCsv', csv: { points: [{ x: 3, y: 3, label: 0 }, { x: 3, y: 3, label: 1 }], names, classNames: ['no', 'yes'] } } });
    const v = show(state);
    expect(finite(v)).toBe(true);
    expect(v.loss!).toBeCloseTo(Math.log(2), 2);
    expect(v.accuracy).toBe(0.5);
  });
});

describe('the graph of the activation functions', () => {
  test('four curves and their slopes, and the values at the chosen input', () => {
    const v = activationView(2);
    expect(v.curves.map((curve) => curve.id)).toEqual(['step', 'sigmoid', 'tanh', 'relu']);
    expect(v.slopes.map((curve) => curve.id)).toEqual(['step', 'sigmoid', 'tanh', 'relu']);
    const row = (id: string) => v.rows.find((r) => r.id === id)!;
    expect(row('sigmoid').value).toBeCloseTo(0.8808, 4);
    expect(row('sigmoid').slope).toBeCloseTo(0.105, 3);
    expect(row('tanh').value).toBeCloseTo(0.964, 3);
    expect(row('relu')).toMatchObject({ value: 2, slope: 1 });
    expect(row('step')).toMatchObject({ value: 1, slope: 0 });
    expect(v.marks).toHaveLength(4);
  });

  test('the input is kept inside the graph, and nothing is ever not a number', () => {
    expect(activationView(99).z).toBe(ACTIVATION_DOMAIN[1]);
    expect(activationView(NaN).z).toBe(0);
    for (const z of [-6, 0, 6]) {
      const v = activationView(z);
      expect([...v.curves, ...v.slopes].every((curve) => curve.points.every((p) => Number.isFinite(p.x) && Number.isFinite(p.y)))).toBe(true);
    }
  });

  test('far from 0 the slopes of sigmoid and tanh are almost 0: such a neuron learns very slowly', () => {
    const v = activationView(6);
    expect(v.rows.find((r) => r.id === 'sigmoid')!.slope).toBeLessThan(0.003);
    expect(v.rows.find((r) => r.id === 'tanh')!.slope).toBeLessThan(0.0001);
    expect(v.rows.find((r) => r.id === 'relu')!.slope).toBe(1);
  });
});
