import { describe, expect, test } from 'vitest';
import { CLASS_DATASETS } from '../../src/ml/classData';
import { fitLogistic, logLoss, probability } from '../../src/ml/logistic';
import {
  CURVE_INITIAL,
  HOURS,
  INITIAL,
  MAX_STEPS,
  computeRun,
  curveView,
  reduce,
  reduceCurve,
  view,
  type Action,
  type CurveAction,
  type CurveState,
  type State,
} from '../../src/playgrounds/logisticState';
import fixture from '../fixtures/classification.json';

const curveAfter = (...actions: CurveAction[]): CurveState => actions.reduce(reduceCurve, CURVE_INITIAL);
function after(...actions: Action[]): State {
  return actions.reduce(reduce, INITIAL);
}
const show = (state: State) => view(state, computeRun(state));

describe('part 1: an S-curve shaped by hand (hours studied, pass or fail)', () => {
  test('starts with a poor curve; 24 students are drawn at height 0 (failed) or 1 (passed)', () => {
    const v = curveView(CURVE_INITIAL);
    expect(HOURS).toHaveLength(24);
    expect(v.points).toHaveLength(24);
    expect(v.points.every((p) => p.y === 0 || p.y === 1)).toBe(true);
    expect(v.loss).toBeGreaterThan(v.bestLoss + 0.1);
  });

  test('the curve is the sigmoid of steepness × (hours − middle): one half at the middle, rising to the right', () => {
    const v = curveView(curveAfter({ type: 'setSteepness', steepness: 2 }, { type: 'setMiddle', middle: 4 }));
    const at = (x: number) => v.curve.reduce((best, p) => (Math.abs(p.x - x) < Math.abs(best.x - x) ? p : best)).y;
    expect(at(4)).toBeCloseTo(0.5, 6);
    expect(at(5)).toBeCloseTo(1 / (1 + Math.exp(-2)), 6);
    for (let i = 1; i < v.curve.length; i++) expect(v.curve[i].y).toBeGreaterThanOrEqual(v.curve[i - 1].y);
    expect(v.curve.every((p) => p.y >= 0 && p.y <= 1)).toBe(true);
  });

  test('"use the best values" jumps to the model scikit-learn finds, and no other setting has a smaller loss', () => {
    const best = curveAfter({ type: 'useBest' });
    const { w, b } = fixture.logistic.passFail;
    expect(best.steepness).toBeCloseTo(w, 2);
    expect(best.middle).toBeCloseTo(-b / w, 2);
    const v = curveView(best);
    expect(v.loss).toBeCloseTo(v.bestLoss, 9);
    for (const [steepness, middle] of [[2, 4.4], [3, 4.5], [2.5, 4], [1, 5]]) {
      expect(curveView(curveAfter({ type: 'setSteepness', steepness }, { type: 'setMiddle', middle })).loss).toBeGreaterThan(v.bestLoss);
    }
  });

  test('the threshold line stands where the curve crosses the threshold', () => {
    const state = curveAfter({ type: 'setSteepness', steepness: 2 }, { type: 'setMiddle', middle: 4 });
    expect(curveView(state).cutX).toBeCloseTo(4, 9);
    const strict = curveView(reduceCurve(state, { type: 'setThreshold', threshold: 0.8 }));
    expect(strict.cutX!).toBeCloseTo(4 + Math.log(4) / 2, 9);
    expect(strict.cutX!).toBeGreaterThan(4);
  });

  test('students right of the line are called "pass"; the four counts add up to all 24 students', () => {
    const v = curveView(curveAfter({ type: 'useBest' }));
    const { rightPass, wrongPass, rightFail, wrongFail } = v.counts;
    expect(rightPass + wrongPass + rightFail + wrongFail).toBe(24);
    expect(rightPass + wrongPass).toBe(HOURS.filter((p) => p.x > v.cutX!).length);
    expect(v.accuracy).toBeCloseTo((rightPass + rightFail) / 24, 12);
    expect(v.accuracy).toBeGreaterThan(0.9);
  });

  test('a stricter threshold never calls more students "pass"', () => {
    const called = (threshold: number) => {
      const { rightPass, wrongPass } = curveView(curveAfter({ type: 'useBest' }, { type: 'setThreshold', threshold })).counts;
      return rightPass + wrongPass;
    };
    expect(called(0.9)).toBeLessThanOrEqual(called(0.5));
    expect(called(0.5)).toBeLessThanOrEqual(called(0.1));
  });

  test('the settings stay inside their ranges, and the line is not drawn when it falls outside the graph', () => {
    expect(curveAfter({ type: 'setSteepness', steepness: 0 }).steepness).toBe(0.1);
    expect(curveAfter({ type: 'setSteepness', steepness: 99 }).steepness).toBe(5);
    expect(curveAfter({ type: 'setMiddle', middle: -4 }).middle).toBe(0);
    expect(curveAfter({ type: 'setThreshold', threshold: 1 }).threshold).toBe(0.95);
    expect(curveAfter({ type: 'setThreshold', threshold: 0 }).threshold).toBe(0.05);
    const outside = curveView(curveAfter({ type: 'setSteepness', steepness: 0.1 }, { type: 'setMiddle', middle: 0 }, { type: 'setThreshold', threshold: 0.95 }));
    expect(outside.cutX).toBeNull(); // the curve never gets up to 0.95 on this graph
    expect(outside.counts.rightPass + outside.counts.wrongPass).toBe(0);
    expect(Number.isFinite(outside.loss)).toBe(true);
  });
});

describe('part 2: two inputs, trained by gradient descent', () => {
  test('starts on the overlapping groups, trained for 100 steps, showing the last step', () => {
    const v = show(INITIAL);
    expect(INITIAL).toMatchObject({ learningRate: 1, steps: 100 });
    expect(v.points).toHaveLength(CLASS_DATASETS.overlap.points.length + 1); // the data, and the test point
    expect(v.step).toBe(100);
    expect(v.lastStep).toBe(100);
    expect(v.message).toBeNull();
  });

  test('the loss falls from ln 2 during training, and the readout follows the chosen step', () => {
    const first = show(after({ type: 'setStepIndex', i: 0 }));
    const last = show(INITIAL);
    expect(first.loss).toBeCloseTo(Math.log(2), 9);
    expect(last.loss).toBeLessThan(0.25);
    expect(first.boundary).toBeNull(); // all weights are 0 before the first step: there is no line yet
    expect(first.regions).toBeNull();
    expect(last.boundary).not.toBeNull();
  });

  test('the coloured regions agree with the model: class 1 exactly where the chance is above one half', () => {
    const v = show(INITIAL);
    const cells = v.regions!.values.length;
    const middle = (index: number) => (10 * (index + 0.5)) / cells;
    for (const [row, column] of [[0, 0], [cells - 1, cells - 1], [10, 50], [50, 10]]) {
      expect(v.regions!.values[row][column]).toBe(probability(v.model!, { x: middle(column), y: middle(row) }) > 0.5 ? 1 : 0);
    }
    expect(v.regions!.kind).toBe('classes');
  });

  test('both ends of the boundary line lie on the edge of the graph, where the chance is one half', () => {
    const v = show(INITIAL);
    for (const end of v.boundary!) {
      expect(probability(v.model!, end)).toBeCloseTo(0.5, 9);
      expect([0, 10].some((edge) => Math.abs(end.x - edge) < 1e-9 || Math.abs(end.y - edge) < 1e-9)).toBe(true);
    }
  });

  test('the test point gets a chance and a class, and it stays on the graph', () => {
    const near1 = show(after({ type: 'moveProbe', p: { x: 9, y: 9 } }));
    const near0 = show(after({ type: 'moveProbe', p: { x: 1, y: 1 } }));
    expect(near1.probeChance!).toBeGreaterThan(0.95);
    expect(near0.probeChance!).toBeLessThan(0.05);
    expect(after({ type: 'moveProbe', p: { x: 99, y: -99 } }).probe).toEqual({ x: 10, y: 0 });
  });

  test('a long run with a good learning rate comes close to the best possible model', () => {
    const state = after({ type: 'setLearningRate', learningRate: 5 }, { type: 'setSteps', steps: MAX_STEPS });
    const best = fitLogistic(CLASS_DATASETS.overlap.points)!;
    expect(show(state).loss!).toBeLessThan(logLoss(CLASS_DATASETS.overlap.points, best) + 2e-3);
  });

  test('groups that a line separates perfectly: the page explains why the weights keep growing; every number is finite', () => {
    const state = after({ type: 'data', action: { type: 'setDataset', dataset: 'blobs' } }, { type: 'setLearningRate', learningRate: 10 }, { type: 'setSteps', steps: MAX_STEPS });
    const v = show(state);
    expect(v.message?.text).toContain('separates the two groups perfectly');
    expect(v.accuracy).toBe(1);
    expect([v.loss!, v.probeChance!, ...v.model!.w, v.model!.b].every(Number.isFinite)).toBe(true);
    expect(v.surface.z.flat().every((value) => value >= 0 && value <= 1)).toBe(true);
  });

  test('a ring around a centre cannot be solved by a straight line: about half of the points stay wrong', () => {
    const v = show(after({ type: 'data', action: { type: 'setDataset', dataset: 'circles' } }));
    expect(v.accuracy!).toBeLessThan(0.7);
    expect(v.message).toBeNull();
  });

  test('with examples of one group only there is no model, no regions, no NaN, and the page says what is missing', () => {
    const oneGroup = { points: [{ x: 1, y: 1, label: 0 }, { x: 2, y: 3, label: 0 }], names: ['a', 'b', 'c'] as [string, string, string], classNames: ['only'] };
    const v = show(after({ type: 'data', action: { type: 'setCsv', csv: oneGroup } }));
    expect(v.message?.text).toBe('The model needs examples of at least two groups.');
    expect(v.model).toBeNull();
    expect(v.regions).toBeNull();
    expect(v.boundary).toBeNull();
    expect(v.loss).toBeNull();
    expect(v.probeChance).toBeNull();
    expect(v.surface.z.flat().every(Number.isFinite)).toBe(true);
  });

  test('a file with three groups: the second group is separated from all the others, and the page says so', () => {
    const three = {
      points: [{ x: 1, y: 1, label: 0 }, { x: 2, y: 1, label: 0 }, { x: 8, y: 8, label: 1 }, { x: 9, y: 7, label: 1 }, { x: 1, y: 9, label: 2 }, { x: 2, y: 8, label: 2 }, { x: 5, y: 5, label: 1 }, { x: 4, y: 6, label: 0 }],
      names: ['a', 'b', 'kind'] as [string, string, string],
      classNames: ['cat', 'dog', 'bird'],
    };
    const v = show(after({ type: 'data', action: { type: 'setCsv', csv: three } }));
    expect(v.message?.text).toContain('"dog"');
    expect(v.message?.text).toContain('3 groups');
    expect(v.model).not.toBeNull();
  });

  test('the settings stay inside their ranges; changing the data or a setting shows the last step again', () => {
    expect(after({ type: 'setLearningRate', learningRate: 999 }).learningRate).toBe(10);
    expect(after({ type: 'setLearningRate', learningRate: 0 }).learningRate).toBe(0.01);
    expect(after({ type: 'setSteps', steps: 99999 }).steps).toBe(MAX_STEPS);
    expect(after({ type: 'setSteps', steps: 0 }).steps).toBe(1);
    const moved = after({ type: 'setStepIndex', i: 3 }, { type: 'setSteps', steps: 50 });
    expect(show(moved).step).toBe(50);
    expect(show(after({ type: 'setStepIndex', i: 3 }, { type: 'data', action: { type: 'addPoint', p: { x: 5, y: 5 } } })).step).toBe(100);
    expect(show(after({ type: 'setStepIndex', i: 999 })).step).toBe(100);
    expect(reduce(moved, { type: 'reset' })).toEqual(INITIAL);
  });

  test('the 3D surface is the chance of class 1 over the whole graph, with every data point at height 0 or 1', () => {
    const v = show(INITIAL);
    expect(v.surface.z).toHaveLength(v.surface.y.length);
    expect(v.surface.z[0]).toHaveLength(v.surface.x.length);
    expect(v.surface.z[3][7]).toBeCloseTo(probability(v.model!, { x: v.surface.x[7], y: v.surface.y[3] }), 12);
    expect(v.surface.points.every((p) => p.z === 0 || p.z === 1)).toBe(true);
    expect(v.surface.points).toHaveLength(CLASS_DATASETS.overlap.points.length);
  });
});
