import { describe, expect, test } from 'vitest';
import wavy from '../../src/data/datasets/wavy.json';
import { boostedPredict, runGradientBoosting } from '../../src/ml/gradientBoosting';
import type { Point } from '../../src/ml/linearRegression';
import { leafCount } from '../../src/ml/tree';
import { buildXgbTree, histogramSplits, runXgb, splitGain } from '../../src/ml/xgb';
import fixture from '../fixtures/trees.json';

const wavyInputs: Point[] = wavy.map((p) => ({ x: p.x, y: 0 }));
const isTest = (index: number) => index % 4 === 3;
const trainInputs = wavyInputs.filter((_, i) => !isTest(i));
const trainAnswers = wavy.filter((_, i) => !isTest(i)).map((p) => p.y);
const tinyInputs: Point[] = [1, 2, 3, 4].map((x) => ({ x, y: 0 }));
const tinyAnswers = [2, 4, 10, 12];

describe('the two formulas, by hand', () => {
  // the errors of the four points around their mean 7 are -5, -3, 3, 5; the best cut is between 2 and 3
  const residuals = [-5, -3, 3, 5];

  test('a leaf answers with the sum of its errors divided by (count + lambda)', () => {
    const values = (lambda: number) => {
      const tree = buildXgbTree(tinyInputs, residuals, { maxDepth: 1, lambda, gamma: 0 });
      return tree.kind === 'split' ? [tree.left.value, tree.right.value] : [];
    };
    expect(values(0)).toEqual([-4, 4]); // -8 / 2: the plain mean
    expect(values(2)).toEqual([-2, 2]); // -8 / (2 + 2): pulled towards 0
    expect(values(1)[0]).toBeCloseTo(-8 / 3, 12);
  });

  test('the gain of a question: left sum² ÷ (left count + lambda) + the same for the right − the same for all together', () => {
    expect(splitGain(-8, 2, 8, 2, 0)).toBe(64); // 64/2 + 64/2 - 0
    expect(splitGain(-8, 2, 8, 2, 2)).toBe(32); // 64/4 + 64/4 - 0
    const tree = buildXgbTree(tinyInputs, residuals, { maxDepth: 1, lambda: 0, gamma: 0 });
    expect(tree.kind === 'split' && tree.gain).toBe(64);
  });

  test('a question whose gain is below gamma is taken away again: the node becomes one leaf', () => {
    expect(buildXgbTree(tinyInputs, residuals, { maxDepth: 1, lambda: 0, gamma: 60 }).kind).toBe('split');
    const pruned = buildXgbTree(tinyInputs, residuals, { maxDepth: 1, lambda: 0, gamma: 70 });
    expect(pruned.kind).toBe('leaf');
    expect(pruned.value).toBe(0);
  });
});

describe('agrees with XGBoost itself', () => {
  test.each(fixture.xgboost.tiny)('one stump on four points, lambda $lambda, gamma $gamma', (expected) => {
    const model = runXgb(tinyInputs, tinyAnswers, { trees: 1, learningRate: 1, maxDepth: 1, lambda: expected.lambda, gamma: expected.gamma });
    expected.staged[0].forEach((value, i) => expect(boostedPredict(model, tinyInputs[i])).toBeCloseTo(value, 5));
  });

  test.each(fixture.xgboost.wavy)('20 rounds on the wavy data: depth $maxDepth, lambda $lambda, gamma $gamma', (expected) => {
    const model = runXgb(trainInputs, trainAnswers, { trees: 20, learningRate: expected.learningRate, maxDepth: expected.maxDepth, lambda: expected.lambda, gamma: expected.gamma });
    expected.staged.forEach((row, round) => {
      // XGBoost keeps its numbers with 7 digits (32-bit floats), so the agreement is to about 3 decimals
      row.forEach((value, i) => expect(boostedPredict(model, wavyInputs[i], round + 1), `round ${round + 1}, point ${i}`).toBeCloseTo(value, 3));
    });
  });
});

describe('what the two settings do', () => {
  test('with lambda 0 and gamma 0 it is plain gradient boosting', () => {
    for (const maxDepth of [1, 2, 3]) {
      const plain = runGradientBoosting(trainInputs, trainAnswers, { trees: 20, learningRate: 0.3, maxDepth });
      const ours = runXgb(trainInputs, trainAnswers, { trees: 20, learningRate: 0.3, maxDepth, lambda: 0, gamma: 0 });
      for (const p of wavyInputs) expect(boostedPredict(ours, p)).toBeCloseTo(boostedPredict(plain, p), 9);
    }
  });

  test('a bigger lambda makes every leaf value smaller, so each tree moves the model less', () => {
    const size = (lambda: number) => {
      const tree = buildXgbTree(trainInputs, trainAnswers.map((y) => y - 19), { maxDepth: 2, lambda, gamma: 0 });
      return Math.max(...trainInputs.map((p) => Math.abs(boostedPredict({ start: 0, learningRate: 1, trees: [tree] }, p))));
    };
    expect(size(5)).toBeLessThan(size(1));
    expect(size(1)).toBeLessThan(size(0));
  });

  test('a bigger gamma leaves fewer leaves; a huge gamma leaves trees with no question at all', () => {
    const leaves = (gamma: number) => runXgb(trainInputs, trainAnswers, { trees: 30, learningRate: 0.3, maxDepth: 3, lambda: 1, gamma }).trees.reduce((sum, tree) => sum + leafCount(tree), 0);
    expect(leaves(20)).toBeLessThan(leaves(0));
    expect(leaves(200)).toBeLessThan(leaves(20));
    expect(leaves(1e9)).toBe(30);
  });

  test('settings out of range are brought back, and nothing is NaN', () => {
    const model = runXgb(trainInputs, trainAnswers, { trees: 5, learningRate: 0.3, maxDepth: 2, lambda: -3, gamma: NaN });
    const zero = runXgb(trainInputs, trainAnswers, { trees: 5, learningRate: 0.3, maxDepth: 2, lambda: 0, gamma: 0 });
    for (const p of wavyInputs) expect(boostedPredict(model, p)).toBe(boostedPredict(zero, p));
    expect(runXgb([], [], { trees: 5, learningRate: 0.3, maxDepth: 2, lambda: 1, gamma: 0 }).trees).toEqual([]);
    const same = runXgb(trainInputs, trainInputs.map(() => 4), { trees: 3, learningRate: 0.3, maxDepth: 2, lambda: 1, gamma: 0 });
    expect(boostedPredict(same, { x: 1, y: 0 })).toBe(4);
  });
});

describe('searching the best question with bins', () => {
  const residuals = trainAnswers.map((y) => y - 19.098);
  const xs = trainInputs.map((p) => p.x);

  test('with as many bins as points, every gap between two points is tried: the exact search', () => {
    const exact = histogramSplits(xs, residuals, xs.length, 1);
    expect(exact.candidates).toHaveLength(xs.length - 1);
    const tree = buildXgbTree(trainInputs, residuals, { maxDepth: 1, lambda: 1, gamma: 0 });
    expect(tree.kind === 'split' && tree.threshold).toBeCloseTo(exact.best!.threshold, 12);
    expect(tree.kind === 'split' && tree.gain).toBeCloseTo(exact.best!.gain, 9);
  });

  test('with B bins only B - 1 places are tried, and the best of them is never better than the exact best', () => {
    const exact = histogramSplits(xs, residuals, xs.length, 1).best!;
    for (const bins of [2, 4, 8, 16]) {
      const found = histogramSplits(xs, residuals, bins, 1);
      expect(found.candidates).toHaveLength(bins - 1);
      expect(found.best!.gain).toBeLessThanOrEqual(exact.gain + 1e-9);
      expect(found.candidates.every((c) => Number.isFinite(c.threshold) && Number.isFinite(c.gain))).toBe(true);
    }
    expect(histogramSplits(xs, residuals, 16, 1).best!.gain).toBeGreaterThan(exact.gain * 0.8); // a few bins already come close
  });

  test('every bin holds about the same number of points', () => {
    const { candidates } = histogramSplits(xs, residuals, 5, 1);
    const sorted = [...xs].sort((a, b) => a - b);
    const below = candidates.map((c) => sorted.filter((x) => x <= c.threshold).length);
    expect(below).toEqual([6, 12, 18, 24]);
  });

  test('odd requests: one bin or fewer gives no candidate; more bins than points is the exact search; equal inputs are not cut apart', () => {
    expect(histogramSplits(xs, residuals, 1, 1)).toEqual({ candidates: [], best: null });
    expect(histogramSplits(xs, residuals, NaN, 1)).toEqual({ candidates: [], best: null });
    expect(histogramSplits(xs, residuals, 500, 1).candidates).toHaveLength(xs.length - 1);
    expect(histogramSplits([1, 1, 1, 1], [1, 2, 3, 4], 4, 1)).toEqual({ candidates: [], best: null });
    expect(histogramSplits([], [], 4, 1)).toEqual({ candidates: [], best: null });
  });
});
