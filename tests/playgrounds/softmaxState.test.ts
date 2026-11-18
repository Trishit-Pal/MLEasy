import { describe, expect, test } from 'vitest';
import { CLASS_DATASETS } from '../../src/ml/classData';
import { classChances, predictClass } from '../../src/ml/softmax';
import {
  INITIAL,
  MAX_STEPS,
  SCORES_INITIAL,
  SCORE_RANGE,
  computeRun,
  reduce,
  reduceScores,
  scoresView,
  view,
  type Action,
  type ScoresAction,
  type ScoresState,
  type State,
} from '../../src/playgrounds/softmaxState';

const scoresAfter = (...actions: ScoresAction[]): ScoresState => actions.reduce(reduceScores, SCORES_INITIAL);
function after(...actions: Action[]): State {
  return actions.reduce(reduce, INITIAL);
}
const show = (state: State) => view(state, computeRun(state));
const sum = (values: number[]) => values.reduce((total, v) => total + v, 0);

describe('part 1: from scores to chances', () => {
  test('starts with the scores 2, 1 and 0 of the worked example: chances 66.5%, 24.5% and 9.0%', () => {
    const v = scoresView(SCORES_INITIAL);
    expect(SCORES_INITIAL.scores).toEqual([2, 1, 0]);
    expect(v.chances.map((c) => Number(c.toFixed(3)))).toEqual([0.665, 0.245, 0.09]);
    expect(v.winner).toBe(0);
    expect(v.bars.map((bar) => bar.height)).toEqual(v.chances);
  });

  test('the chances always add up to 1, whatever the sliders say', () => {
    for (const scores of [[5, 5, 5], [-5, 0, 5], [5, -5, -5], [0.3, -1.2, 4.4]]) {
      const state = scores.reduce((s, value, index) => reduceScores(s, { type: 'setScore', index, value }), SCORES_INITIAL);
      expect(sum(scoresView(state).chances)).toBeCloseTo(1, 12);
    }
  });

  test('raising one score raises its own chance and lowers the others', () => {
    const before = scoresView(SCORES_INITIAL).chances;
    const afterRaise = scoresView(scoresAfter({ type: 'setScore', index: 2, value: 3 })).chances;
    expect(afterRaise[2]).toBeGreaterThan(before[2]);
    expect(afterRaise[0]).toBeLessThan(before[0]);
    expect(afterRaise[1]).toBeLessThan(before[1]);
    expect(scoresView(scoresAfter({ type: 'setScore', index: 2, value: 3 })).winner).toBe(2);
  });

  test('a score stays inside the slider range, and a wrong index changes nothing', () => {
    expect(scoresAfter({ type: 'setScore', index: 0, value: 99 }).scores[0]).toBe(SCORE_RANGE[1]);
    expect(scoresAfter({ type: 'setScore', index: 0, value: -99 }).scores[0]).toBe(SCORE_RANGE[0]);
    expect(scoresAfter({ type: 'setScore', index: 7, value: 1 })).toBe(SCORES_INITIAL);
    expect(scoresAfter({ type: 'setScore', index: 1, value: NaN })).toBe(SCORES_INITIAL);
    expect(reduceScores(scoresAfter({ type: 'setScore', index: 0, value: 4 }), { type: 'reset' })).toEqual(SCORES_INITIAL);
  });
});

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
