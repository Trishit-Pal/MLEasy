import { describe, expect, test } from 'vitest';
import { CLASS_DATASETS } from '../../src/ml/classData';
import { classChances, predictClass } from '../../src/ml/softmax';
import { INITIAL, MAX_STEPS, computeRun, reduce, view, type Action, type State } from '../../src/playgrounds/softmaxState';

function after(...actions: Action[]): State {
  return actions.reduce(reduce, INITIAL);
}
const show = (state: State) => view(state, computeRun(state));
const sum = (values: number[]) => values.reduce((total, v) => total + v, 0);

describe('part 2: three groups, trained by gradient descent', () => {
  test('starts on the three-group data, trained for 100 steps, showing the last step', () => {
    const v = show(INITIAL);
    expect(INITIAL.data.dataset).toBe('three');
    expect(v.points).toHaveLength(CLASS_DATASETS.three.points.length + 1);
    expect(v.step).toBe(100);
    expect(v.classes).toBe(3);
    expect(v.message).toBeNull();
    expect(v.accuracy!).toBeGreaterThan(0.9);
  });

  test('before the first step every class has one third, the loss is ln 3 and there are no regions', () => {
    const v = show(after({ type: 'setStepIndex', i: 0 }));
    expect(v.loss!).toBeCloseTo(Math.log(3), 9);
    expect(v.probeChances).toEqual([1 / 3, 1 / 3, 1 / 3]);
    expect(v.regions).toBeNull();
  });

  test('the coloured regions show the class with the highest chance, and all three classes get an area', () => {
    const v = show(INITIAL);
    const cells = v.regions!.values.length;
    const middle = (index: number) => (10 * (index + 0.5)) / cells;
    for (const [row, column] of [[0, 0], [5, cells - 5], [cells - 5, cells / 2], [40, 40]]) {
      expect(v.regions!.values[row][column]).toBe(predictClass(v.model!, { x: middle(column), y: middle(row) }));
    }
    expect(new Set(v.regions!.values.flat())).toEqual(new Set([0, 1, 2]));
  });

  test('the test point gets a chance for every class; the bars show them and they add up to 1', () => {
    const v = show(after({ type: 'moveProbe', p: { x: 2, y: 2 } }));
    expect(v.probeChances).toEqual(classChances(v.model!, { x: 2, y: 2 }));
    expect(sum(v.probeChances!)).toBeCloseTo(1, 12);
    expect(v.probeBars.map((bar) => bar.height)).toEqual(v.probeChances);
    expect(v.probeBars.map((bar) => bar.series)).toEqual([0, 1, 2]);
    expect(v.probeClass).toBe(predictClass(v.model!, { x: 2, y: 2 }));
    expect(after({ type: 'moveProbe', p: { x: -5, y: 50 } }).probe).toEqual({ x: 0, y: 10 });
  });

  test('with data of two groups the model has two classes, and it still works', () => {
    const v = show(after({ type: 'data', action: { type: 'setDataset', dataset: 'overlap' } }));
    expect(v.classes).toBe(2);
    expect(v.probeChances).toHaveLength(2);
    expect(new Set(v.regions!.values.flat())).toEqual(new Set([0, 1]));
  });

  test('a file with four groups gives four classes; one group only gives a message and no numbers', () => {
    const four = {
      points: [0, 1, 2, 3].flatMap((label) => [{ x: 1 + 2 * label, y: 1 + label, label }, { x: 2 + 2 * label, y: 2 + label, label }]),
      names: ['a', 'b', 'c'] as [string, string, string],
      classNames: ['w', 'x', 'y', 'z'],
    };
    const v = show(after({ type: 'data', action: { type: 'setCsv', csv: four } }));
    expect(v.classes).toBe(4);
    expect(v.probeChances).toHaveLength(4);

    const one = { points: [{ x: 1, y: 1, label: 0 }, { x: 2, y: 2, label: 0 }], names: ['a', 'b', 'c'] as [string, string, string], classNames: ['only'] };
    const empty = show(after({ type: 'data', action: { type: 'setCsv', csv: one } }));
    expect(empty.message?.text).toBe('The model needs examples of at least two groups.');
    expect(empty.model).toBeNull();
    expect(empty.regions).toBeNull();
    expect(empty.probeChances).toBeNull();
    expect(empty.probeBars).toEqual([]);
    expect(empty.loss).toBeNull();
  });

  test('the settings stay inside their ranges; changing the data or a setting shows the last step again', () => {
    expect(after({ type: 'setLearningRate', learningRate: 999 }).learningRate).toBe(10);
    expect(after({ type: 'setLearningRate', learningRate: 0 }).learningRate).toBe(0.01);
    expect(after({ type: 'setSteps', steps: 99999 }).steps).toBe(MAX_STEPS);
    expect(after({ type: 'setSteps', steps: 0 }).steps).toBe(1);
    expect(show(after({ type: 'setStepIndex', i: 3 }, { type: 'setSteps', steps: 50 })).step).toBe(50);
    expect(show(after({ type: 'setStepIndex', i: 3 }, { type: 'data', action: { type: 'addPoint', p: { x: 5, y: 5 } } })).step).toBe(100);
    expect(reduce(after({ type: 'setStepIndex', i: 3 }), { type: 'reset' })).toEqual(INITIAL);
  });

  test('at both ends of the learning rate, with the most steps, every number handed to the page is finite', () => {
    for (const learningRate of [0.01, 10]) {
      const v = show(after({ type: 'setLearningRate', learningRate }, { type: 'setSteps', steps: MAX_STEPS }));
      expect([v.loss!, v.accuracy!, ...v.probeChances!, ...v.lossCurve.map((p) => p.y)].every(Number.isFinite), `rate ${learningRate}`).toBe(true);
    }
  });
});
