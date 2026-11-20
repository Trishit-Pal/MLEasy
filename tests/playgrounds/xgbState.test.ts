import { describe, expect, test } from 'vitest';
import { TRAIN_POINTS } from '../../src/playgrounds/boostingState';
import {
  BINS_INITIAL,
  BINS_RANGE,
  GAMMA_RANGE,
  INITIAL,
  LAMBDA_RANGE,
  binsView,
  computePlain,
  computeRun,
  reduce,
  reduceBins,
  view,
  type Action,
  type State,
} from '../../src/playgrounds/xgbState';

function after(...actions: Action[]): State {
  return actions.reduce(reduce, INITIAL);
}
const show = (state: State) => view(state, computeRun(state), computePlain(state));
const mean = (values: number[]) => values.reduce((sum, v) => sum + v, 0) / values.length;

describe('the playground with lambda and gamma', () => {
  test('starts with the defaults of XGBoost (lambda 1, gamma 0) and 100 trees of depth 3, showing the last one', () => {
    const v = show(INITIAL);
    expect(INITIAL).toMatchObject({ lambda: 1, gamma: 0, maxDepth: 3 });
    expect(v.step).toBe(100);
    expect(v.lastStep).toBe(100);
    expect(v.points).toHaveLength(40);
    expect(v.lossTrain).toHaveLength(101);
    expect(v.lossTest).toHaveLength(101);
    expect(v.lossPlain).toHaveLength(101);
  });

  test('before the first tree the model is the mean of the training answers', () => {
    const v = show(after({ type: 'setStepIndex', i: 0 }));
    const start = mean(TRAIN_POINTS.map((p) => p.y));
    expect(v.modelPath.every((p) => Math.abs(p.y - start) < 1e-9)).toBe(true);
    expect(v.trainLoss).toBeCloseTo(mean(TRAIN_POINTS.map((p) => (p.y - start) ** 2)), 9);
  });

  test('with lambda 0 and gamma 0 it is plain gradient boosting: the same test losses and the same number of leaves', () => {
    const v = show(after({ type: 'setLambda', lambda: 0 }));
    v.lossTest.forEach((p, i) => expect(p.y).toBeCloseTo(v.lossPlain[i].y, 9));
    expect(v.leaves).toBe(v.plainLeaves);
    // nearly every tree asks a question; only at the very end the errors are so small that nothing is left to gain
    expect(v.treesWithoutQuestion).toBeLessThanOrEqual(2);
  });

  test('plain boosting overfits here: its test loss ends well above its best value', () => {
    const v = show(INITIAL);
    const plain = v.lossPlain.map((p) => p.y);
    expect(v.plainFinalTestLoss).toBeCloseTo(plain[100], 12);
    expect(v.plainFinalTestLoss).toBeGreaterThan(Math.min(...plain) + 4); // 26.1 against 20.0
  });

  test('gamma takes away questions that gain little: far fewer leaves, later trees ask nothing, and the test loss ends lower', () => {
    const v = show(after({ type: 'setLambda', lambda: 0 }, { type: 'setGamma', gamma: 10 }));
    expect(v.leaves).toBeLessThan(v.plainLeaves / 3); // 130 against 661
    expect(v.treesWithoutQuestion).toBeGreaterThan(50);
    expect(v.testLoss).toBeLessThan(v.plainFinalTestLoss - 3); // 21.4 against 26.1
    expect(v.trainLoss).toBeGreaterThan(1); // it no longer learns the training points by heart
  });

  test('a big lambda makes every step smaller: the test loss ends lower than with plain boosting', () => {
    const v = show(after({ type: 'setLambda', lambda: 20 }));
    expect(v.testLoss).toBeLessThan(v.plainFinalTestLoss - 3); // 21.8 against 26.1
    expect(v.leaves).toBeGreaterThan(v.plainLeaves * 0.9); // lambda does not remove questions
  });

  test('a gamma that is far too big leaves a model that is too simple', () => {
    const v = show(after({ type: 'setGamma', gamma: 100 }));
    expect(v.trainLoss).toBeGreaterThan(10);
    expect(v.testLoss).toBeGreaterThan(v.bestTestLoss - 1e-9);
    expect(v.testLoss).toBeGreaterThan(28);
  });

  test('the best number of trees is where the test loss is lowest', () => {
    const v = show(INITIAL);
    const losses = v.lossTest.map((p) => p.y);
    expect(v.bestTestLoss).toBe(Math.min(...losses));
    expect(losses[v.bestTrees]).toBe(v.bestTestLoss);
  });

  test('settings stay in range; a change shows the last tree again; Reset restores the start', () => {
    expect(after({ type: 'setLambda', lambda: -5 }).lambda).toBe(LAMBDA_RANGE[0]);
    expect(after({ type: 'setLambda', lambda: 500 }).lambda).toBe(LAMBDA_RANGE[1]);
    expect(after({ type: 'setLambda', lambda: NaN }).lambda).toBe(1);
    expect(after({ type: 'setGamma', gamma: -1 }).gamma).toBe(GAMMA_RANGE[0]);
    expect(after({ type: 'setGamma', gamma: 1e9 }).gamma).toBe(GAMMA_RANGE[1]);
    expect(after({ type: 'setMaxDepth', maxDepth: 0 }).maxDepth).toBe(1);
    expect(after({ type: 'setMaxDepth', maxDepth: 9 }).maxDepth).toBe(4);
    expect(show(after({ type: 'setStepIndex', i: 3 })).step).toBe(3);
    expect(show(after({ type: 'setStepIndex', i: 3 }, { type: 'setGamma', gamma: 5 })).step).toBe(100);
    expect(show(after({ type: 'setStepIndex', i: 999 })).step).toBe(100);
    expect(reduce(after({ type: 'setGamma', gamma: 5 }, { type: 'setLambda', lambda: 3 }), { type: 'reset' })).toEqual(INITIAL);
  });

  test('at every corner of the sliders, all the numbers handed to the page are finite', () => {
    for (const lambda of LAMBDA_RANGE) for (const gamma of GAMMA_RANGE) for (const maxDepth of [1, 4]) for (const i of [0, 1, 100]) {
      const v = show(after({ type: 'setLambda', lambda }, { type: 'setGamma', gamma }, { type: 'setMaxDepth', maxDepth }, { type: 'setStepIndex', i }));
      const numbers = [...v.modelPath.map((p) => p.y), ...v.lossTrain.map((p) => p.y), ...v.lossTest.map((p) => p.y), ...v.lossPlain.map((p) => p.y), v.trainLoss, v.testLoss, v.bestTestLoss, v.lossTop, v.leaves];
      expect(numbers.every(Number.isFinite), `lambda ${lambda}, gamma ${gamma}, depth ${maxDepth}, step ${i}`).toBe(true);
    }
  });
});

describe('the search with bins', () => {
  test('8 bins: 7 places are tried instead of 29, and the best of them is close to the exact best', () => {
    const v = binsView(BINS_INITIAL);
    expect(BINS_INITIAL.bins).toBe(8);
    expect(v.bars).toHaveLength(7);
    expect(v.tried).toBe(7);
    expect(v.exactTried).toBe(29);
    expect(v.curve).toHaveLength(29);
    expect(v.best.gain).toBeLessThanOrEqual(v.exactBest.gain);
    expect(v.best.gain).toBeGreaterThan(v.exactBest.gain * 0.9);
    expect(v.gainTop).toBeGreaterThanOrEqual(v.exactBest.gain);
  });

  test('exactly one bar is marked as the best one, and it is the tallest', () => {
    const v = binsView(BINS_INITIAL);
    const marked = v.bars.filter((bar) => !bar.faint);
    expect(marked).toHaveLength(1);
    expect(marked[0].height).toBe(Math.max(...v.bars.map((bar) => bar.height)));
    expect(marked[0].x).toBeCloseTo(v.best.threshold, 12);
  });

  test('the curve of the exact search runs from left to right and never has a NaN', () => {
    const v = binsView(BINS_INITIAL);
    for (let i = 1; i < v.curve.length; i++) expect(v.curve[i].x).toBeGreaterThan(v.curve[i - 1].x);
    expect(v.curve.every((p) => Number.isFinite(p.y) && p.y >= 0)).toBe(true);
  });

  test('with 30 bins (as many as points) the search with bins is the exact search', () => {
    const v = binsView(reduceBins(BINS_INITIAL, { type: 'setBins', bins: 30 }));
    expect(v.tried).toBe(29);
    expect(v.best).toEqual(v.exactBest);
  });

  test('the number of bins stays between 2 and 30, and Reset brings back 8', () => {
    expect(reduceBins(BINS_INITIAL, { type: 'setBins', bins: 0 }).bins).toBe(BINS_RANGE[0]);
    expect(reduceBins(BINS_INITIAL, { type: 'setBins', bins: 999 }).bins).toBe(BINS_RANGE[1]);
    expect(reduceBins(BINS_INITIAL, { type: 'setBins', bins: NaN })).toEqual(BINS_INITIAL);
    expect(reduceBins(reduceBins(BINS_INITIAL, { type: 'setBins', bins: 4 }), { type: 'reset' })).toEqual(BINS_INITIAL);
    expect(binsView(reduceBins(BINS_INITIAL, { type: 'setBins', bins: 2 })).bars).toHaveLength(1);
  });
});
