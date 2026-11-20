import { describe, expect, test } from 'vitest';
import { boostedPredict, runGradientBoosting, stagedLoss } from '../../src/ml/gradientBoosting';
import type { Point } from '../../src/ml/linearRegression';
import {
  INITIAL,
  POINT_CAP,
  SURFACE_INITIAL,
  TEST_POINTS,
  TRAIN_POINTS,
  computeRun,
  computeSurfaceModel,
  reduce,
  reduceSurface,
  surfaceView,
  view,
  type Action,
  type State,
} from '../../src/playgrounds/boostingState';

function after(...actions: Action[]): State {
  return actions.reduce(reduce, INITIAL);
}
const show = (state: State) => view(state, computeRun(state));
const mean = (values: number[]) => values.reduce((sum, v) => sum + v, 0) / values.length;
const flat = (p: Point): Point => ({ x: p.x, y: 0 });
const trainMean = mean(TRAIN_POINTS.map((p) => p.y));

/** The height of a path made of flat pieces at a place x (the piece that x lies in). */
function heightAt(path: Point[], x: number): number {
  for (let i = 0; i < path.length - 1; i += 2) if (x >= path[i].x && x <= path[i + 1].x) return path[i].y;
  throw new Error(`no piece at ${x}`);
}

describe('the gradient boosting playground', () => {
  test('starts with 30 training points, 10 test points, 100 small trees and a learning rate of 0.1, showing the last round', () => {
    const v = show(INITIAL);
    expect(INITIAL).toMatchObject({ learningRate: 0.1, maxDepth: 2, trees: 100 });
    expect(TRAIN_POINTS).toHaveLength(30);
    expect(TEST_POINTS).toHaveLength(10);
    expect(v.points).toHaveLength(40);
    expect(v.trainCount).toBe(30);
    expect(v.step).toBe(100);
    expect(v.lastStep).toBe(100);
    expect(v.message).toBeNull();
  });

  test('before the first tree: the model is a flat line at the mean, and the errors are the answers minus the mean', () => {
    const v = show(after({ type: 'setStepIndex', i: 0 }));
    expect(v.modelPath.every((p) => Math.abs(p.y - trainMean) < 1e-9)).toBe(true);
    expect(v.treePath).toBeNull();
    v.residualPoints.forEach((p, i) => expect(p.y).toBeCloseTo(TRAIN_POINTS[i].y - trainMean, 9));
    expect(v.trainLoss).toBeCloseTo(mean(TRAIN_POINTS.map((p) => (p.y - trainMean) ** 2)), 9);
  });

  test('round 1: the small tree is fitted to those errors, and a tenth of it is added to the model', () => {
    const v = show(after({ type: 'setStepIndex', i: 1 }));
    const model = runGradientBoosting(TRAIN_POINTS.map(flat), TRAIN_POINTS.map((p) => p.y), { trees: 100, learningRate: 0.1, maxDepth: 2 });
    for (const x of [0.3, 1.7, 2.6, 4.1, 4.9]) {
      expect(heightAt(v.modelPath, x)).toBeCloseTo(boostedPredict(model, { x, y: 0 }, 1), 9);
      expect(heightAt(v.treePath!, x)).toBeCloseTo((boostedPredict(model, { x, y: 0 }, 1) - trainMean) / 0.1, 9);
    }
    // the errors shown are the ones this tree was fitted to: the errors before it
    v.residualPoints.forEach((p, i) => expect(p.y).toBeCloseTo(TRAIN_POINTS[i].y - trainMean, 9));
  });

  test('a later round shows the errors that are left before it, which are smaller than at the start', () => {
    const start = show(after({ type: 'setStepIndex', i: 0 }));
    const later = show(after({ type: 'setStepIndex', i: 30 }));
    const size = (points: Point[]) => mean(points.map((p) => Math.abs(p.y)));
    expect(size(later.residualPoints)).toBeLessThan(size(start.residualPoints) / 2);
    expect(later.residualDomain).toEqual(start.residualDomain); // the axis stays, so the shrinking can be seen
    expect(later.residualPoints.every((p) => p.y >= later.residualDomain[0] && p.y <= later.residualDomain[1])).toBe(true);
  });

  test('the loss curves have one point for 0 trees and one for every tree, on training and on test points', () => {
    const v = show(INITIAL);
    const model = runGradientBoosting(TRAIN_POINTS.map(flat), TRAIN_POINTS.map((p) => p.y), { trees: 100, learningRate: 0.1, maxDepth: 2 });
    const expected = stagedLoss(model, TEST_POINTS.map(flat), TEST_POINTS.map((p) => p.y));
    expect(v.lossTrain).toHaveLength(101);
    expect(v.lossTest.map((p) => p.x)).toEqual(Array.from({ length: 101 }, (_, i) => i));
    v.lossTest.forEach((p, i) => expect(p.y).toBeCloseTo(expected[i], 9));
    expect(v.lossTop).toBeGreaterThanOrEqual(Math.max(...v.lossTest.map((p) => p.y), ...v.lossTrain.map((p) => p.y)));
  });

  test('the test loss falls, then rises again; the view names the best number of trees (Review Focus 5)', () => {
    const v = show(INITIAL);
    expect(v.bestTrees).toBe(40);
    expect(v.bestTestLoss).toBeCloseTo(20.5, 1);
    expect(v.testLoss).toBeGreaterThan(v.bestTestLoss + 2); // after 100 trees: about 23
    expect(v.trainLoss).toBeLessThan(0.5); // while the training loss is nearly zero
    expect(v.isStillFalling).toBe(false);
  });

  test('a tiny learning rate: the test loss is still falling at the last tree, and the view says so', () => {
    const v = show(after({ type: 'setLearningRate', learningRate: 0.01 }));
    expect(v.bestTrees).toBe(100);
    expect(v.isStillFalling).toBe(true);
  });

  test('learning rate at both ends with 100 deep trees: every number handed to the page is finite', () => {
    for (const learningRate of [0.01, 1]) {
      for (const i of [0, 1, 50, 100]) {
        const v = show(after({ type: 'setLearningRate', learningRate }, { type: 'setMaxDepth', maxDepth: 4 }, { type: 'setStepIndex', i }));
        const numbers = [
          ...v.modelPath.flatMap((p) => [p.x, p.y]),
          ...(v.treePath ?? []).map((p) => p.y),
          ...v.residualPoints.map((p) => p.y),
          ...v.lossTrain.map((p) => p.y),
          ...v.lossTest.map((p) => p.y),
          v.trainLoss,
          v.testLoss,
          v.bestTestLoss,
          v.lossTop,
        ];
        expect(numbers.every(Number.isFinite), `rate ${learningRate}, step ${i}`).toBe(true);
      }
    }
  });

  test('a clicked point joins the training points; with a full learning rate and deep trees the model runs right through it', () => {
    const outlier = { x: 2.5, y: 44 };
    const state = after({ type: 'addPoint', p: outlier }, { type: 'setLearningRate', learningRate: 1 }, { type: 'setMaxDepth', maxDepth: 4 });
    const v = show(state);
    expect(v.trainCount).toBe(31);
    expect(v.points[30]).toMatchObject({ x: 2.5, y: 44, kind: 'added' });
    expect(heightAt(v.modelPath, 2.5)).toBeCloseTo(44, 6);
  });

  test('a training point can be dragged, inside the graph only; test points do not move', () => {
    const state = after({ type: 'movePoint', index: 0, p: { x: 99, y: -99 } });
    expect(state.train[0]).toEqual({ x: 5, y: -5 });
    expect(INITIAL.train[0]).toEqual(TRAIN_POINTS[0]); // the start state is not changed
    expect(after({ type: 'movePoint', index: 35, p: { x: 1, y: 1 } })).toEqual(INITIAL);
    expect(after({ type: 'movePoint', index: 0, p: { x: NaN, y: 1 } })).toEqual(INITIAL);
    expect(show(INITIAL).movable).toEqual(Array.from({ length: 30 }, (_, i) => i));
  });

  test(`at most ${POINT_CAP} training points; then a message says that the graph is full`, () => {
    let state = INITIAL;
    for (let i = 0; i < 50; i++) state = reduce(state, { type: 'addPoint', p: { x: (i % 10) / 2, y: 10 + i / 5 } });
    expect(state.train).toHaveLength(POINT_CAP);
    expect(show(state).message?.text).toContain(`at most ${POINT_CAP}`);
  });

  test('settings stay in range; changing a setting or the data shows the last round again; Reset restores everything', () => {
    expect(after({ type: 'setLearningRate', learningRate: 0 }).learningRate).toBe(0.01);
    expect(after({ type: 'setLearningRate', learningRate: 9 }).learningRate).toBe(1);
    expect(after({ type: 'setLearningRate', learningRate: NaN }).learningRate).toBe(0.1);
    expect(after({ type: 'setMaxDepth', maxDepth: 0 }).maxDepth).toBe(1);
    expect(after({ type: 'setMaxDepth', maxDepth: 2.6 }).maxDepth).toBe(3);
    expect(after({ type: 'setMaxDepth', maxDepth: 99 }).maxDepth).toBe(4);
    expect(after({ type: 'setTrees', trees: 0 }).trees).toBe(1);
    expect(after({ type: 'setTrees', trees: 999 }).trees).toBe(100);
    expect(show(after({ type: 'setStepIndex', i: 3 }, { type: 'setTrees', trees: 20 })).step).toBe(20);
    expect(show(after({ type: 'setStepIndex', i: 3 }, { type: 'addPoint', p: { x: 1, y: 1 } })).step).toBe(100);
    expect(show(after({ type: 'setStepIndex', i: 999 })).step).toBe(100);
    expect(reduce(after({ type: 'addPoint', p: { x: 1, y: 1 } }, { type: 'setTrees', trees: 5 }), { type: 'reset' })).toEqual(INITIAL);
  });
});

describe('the 3D picture: the sum of small trees over two inputs', () => {
  const model = computeSurfaceModel(SURFACE_INITIAL);

  test('with 0 trees the surface is flat at the mean; the loss falls as trees are added', () => {
    const none = surfaceView(reduceSurface(SURFACE_INITIAL, { type: 'setRounds', rounds: 0 }), model);
    const heights = none.surface.z.flat();
    expect(Math.max(...heights) - Math.min(...heights)).toBeLessThan(1e-9);
    const few = surfaceView(reduceSurface(SURFACE_INITIAL, { type: 'setRounds', rounds: 5 }), model);
    const many = surfaceView(reduceSurface(SURFACE_INITIAL, { type: 'setRounds', rounds: 50 }), model);
    expect(few.loss).toBeLessThan(none.loss);
    expect(many.loss).toBeLessThan(few.loss);
    expect(many.surface.z.flat().every(Number.isFinite)).toBe(true);
    expect(new Set(many.surface.z.flat().map((v) => v.toFixed(6))).size).toBeGreaterThan(new Set(few.surface.z.flat().map((v) => v.toFixed(6))).size);
  });

  test('the rounds stay between 0 and 50 and Reset brings back the start', () => {
    expect(reduceSurface(SURFACE_INITIAL, { type: 'setRounds', rounds: -4 }).rounds).toBe(0);
    expect(reduceSurface(SURFACE_INITIAL, { type: 'setRounds', rounds: 400 }).rounds).toBe(50);
    expect(reduceSurface(SURFACE_INITIAL, { type: 'setRounds', rounds: NaN })).toEqual(SURFACE_INITIAL);
    expect(reduceSurface(reduceSurface(SURFACE_INITIAL, { type: 'setRounds', rounds: 3 }), { type: 'reset' })).toEqual(SURFACE_INITIAL);
  });
});
