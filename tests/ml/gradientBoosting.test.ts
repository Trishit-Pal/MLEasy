import { describe, expect, test } from 'vitest';
import ageSalary from '../../src/data/datasets/age-salary.json';
import wavy from '../../src/data/datasets/wavy.json';
import { MAX_BOOSTED_TREES, boostedPredict, runGradientBoosting, stagedLoss } from '../../src/ml/gradientBoosting';
import type { Point } from '../../src/ml/linearRegression';
import fixture from '../fixtures/trees.json';

const mean = (values: number[]) => values.reduce((sum, v) => sum + v, 0) / values.length;
const wavyInputs: Point[] = wavy.map((p) => ({ x: p.x, y: 0 }));
const isTest = (index: number) => index % 4 === 3;
const trainInputs = wavyInputs.filter((_, i) => !isTest(i));
const trainAnswers = wavy.filter((_, i) => !isTest(i)).map((p) => p.y);
const people: Point[] = ageSalary.map((row) => ({ x: row.age, y: row.salary / 1000 }));
const spend = ageSalary.map((row) => row.spend);

describe('gradient boosting agrees with scikit-learn after every round', () => {
  test.each(fixture.gradientBoosting.wavy)('one input, learning rate $learningRate, depth $maxDepth: 20 rounds', (expected) => {
    const model = runGradientBoosting(trainInputs, trainAnswers, { trees: 20, learningRate: expected.learningRate, maxDepth: expected.maxDepth });
    expect(model.start).toBeCloseTo(expected.start, 9);
    expected.staged.forEach((row, round) => {
      row.forEach((value, i) => expect(boostedPredict(model, wavyInputs[i], round + 1), `round ${round + 1}, point ${i}`).toBeCloseTo(value, 6));
    });
    const losses = stagedLoss(model, trainInputs, trainAnswers);
    expected.trainLoss.forEach((value, round) => expect(losses[round + 1]).toBeCloseTo(value, 6));
  });

  test('two inputs (age and salary): 20 rounds', () => {
    const expected = fixture.gradientBoosting.people[0];
    const model = runGradientBoosting(people, spend, { trees: 20, learningRate: expected.learningRate, maxDepth: expected.maxDepth });
    expected.staged.forEach((row, round) => {
      row.forEach((value, i) => expect(boostedPredict(model, people[i], round + 1), `round ${round + 1}, person ${i}`).toBeCloseTo(value, 5));
    });
  });
});

describe('two rounds by hand', () => {
  // four points: the answers 2, 4, 10, 12. Stumps (depth 1), learning rate 0.5.
  const inputs: Point[] = [1, 2, 3, 4].map((x) => ({ x, y: 0 }));
  const answers = [2, 4, 10, 12];
  const model = runGradientBoosting(inputs, answers, { trees: 2, learningRate: 0.5, maxDepth: 1 });

  test('before the first tree, the prediction is the mean of the answers', () => {
    expect(model.start).toBe(7);
    expect(boostedPredict(model, inputs[0], 0)).toBe(7);
  });

  test('round 1: a stump is fitted to the errors (-5, -3, 3, 5) and half of it is added', () => {
    // the stump cuts between 2 and 3 and answers -4 on the left, +4 on the right
    expect(inputs.map((p) => boostedPredict(model, p, 1))).toEqual([5, 5, 9, 9]);
  });

  test('round 2: the errors are now (-3, -1, 1, 3); the same cut answers -2 and +2, and half of that is added', () => {
    expect(inputs.map((p) => boostedPredict(model, p, 2))).toEqual([4, 4, 10, 10]);
    expect(inputs.map((p) => boostedPredict(model, p))).toEqual([4, 4, 10, 10]);
  });

  test('the loss after 0, 1 and 2 rounds is the mean of the squared errors: 17, 5, 2', () => {
    expect(stagedLoss(model, inputs, answers)).toEqual([17, 5, 2]);
  });
});

describe('edge cases', () => {
  test('learning rate 1 with deep trees learns the training points by heart: the training loss falls to zero', () => {
    const model = runGradientBoosting(trainInputs, trainAnswers, { trees: 100, learningRate: 1, maxDepth: 4 });
    const losses = stagedLoss(model, trainInputs, trainAnswers);
    expect(losses[100]).toBeLessThan(1e-9);
    expect(losses.every(Number.isFinite)).toBe(true);
  });

  test('the training loss never rises from one round to the next', () => {
    for (const [learningRate, maxDepth] of [[0.01, 1], [0.3, 2], [1, 4]]) {
      const model = runGradientBoosting(trainInputs, trainAnswers, { trees: 100, learningRate, maxDepth });
      const losses = stagedLoss(model, trainInputs, trainAnswers);
      for (let i = 1; i < losses.length; i++) expect(losses[i]).toBeLessThanOrEqual(losses[i - 1] + 1e-9);
    }
  });

  test('a tiny learning rate moves slowly: after 100 rounds at 0.01 most of the error is still there', () => {
    const model = runGradientBoosting(trainInputs, trainAnswers, { trees: 100, learningRate: 0.01, maxDepth: 2 });
    const losses = stagedLoss(model, trainInputs, trainAnswers);
    expect(losses[100]).toBeGreaterThan(losses[0] * 0.1);
    expect(losses[100]).toBeLessThan(losses[0]);
  });

  test('all answers the same: every tree is a single leaf of 0 and the prediction stays at that answer', () => {
    const model = runGradientBoosting(trainInputs, trainInputs.map(() => 5), { trees: 10, learningRate: 0.3, maxDepth: 3 });
    expect(boostedPredict(model, { x: 2, y: 0 })).toBe(5);
    expect(model.trees.every((tree) => tree.kind === 'leaf')).toBe(true);
  });

  test('no points: the prediction is 0 and nothing is NaN', () => {
    const model = runGradientBoosting([], [], { trees: 5, learningRate: 0.3, maxDepth: 2 });
    expect(model.trees).toEqual([]);
    expect(boostedPredict(model, { x: 1, y: 1 })).toBe(0);
    expect(stagedLoss(model, [], [])).toEqual([0]);
  });

  test('settings out of range are brought back: trees 0 to 100 (whole numbers), learning rate above 0 up to 1', () => {
    const count = (trees: number) => runGradientBoosting(trainInputs, trainAnswers, { trees, learningRate: 0.3, maxDepth: 1 }).trees.length;
    expect(count(-3)).toBe(0);
    expect(count(2.6)).toBe(3);
    expect(count(5000)).toBe(MAX_BOOSTED_TREES);
    expect(count(NaN)).toBe(0);
    expect(runGradientBoosting(trainInputs, trainAnswers, { trees: 3, learningRate: 7, maxDepth: 1 }).learningRate).toBe(1);
    expect(runGradientBoosting(trainInputs, trainAnswers, { trees: 3, learningRate: -1, maxDepth: 1 }).learningRate).toBeGreaterThan(0);
    expect(runGradientBoosting(trainInputs, trainAnswers, { trees: 3, learningRate: NaN, maxDepth: 1 }).learningRate).toBeGreaterThan(0);
  });

  test('upTo beyond the number of trees means all the trees; below 0 means none', () => {
    const model = runGradientBoosting(trainInputs, trainAnswers, { trees: 5, learningRate: 0.3, maxDepth: 2 });
    const p = { x: 2.5, y: 0 };
    expect(boostedPredict(model, p, 99)).toBe(boostedPredict(model, p));
    expect(boostedPredict(model, p, -2)).toBe(mean(trainAnswers));
  });
});
