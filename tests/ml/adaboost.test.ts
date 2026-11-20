import { describe, expect, test } from 'vitest';
import { CLASS_DATASETS, type ClassDatasetId, type Labelled } from '../../src/ml/classData';
import { adaBoostPredict, adaBoostScore, runAdaBoost } from '../../src/ml/adaboost';
import fixture from '../fixtures/trees.json';

const sum = (values: number[]) => values.reduce((total, v) => total + v, 0);
const accuracy = (points: Labelled[], predict: (p: Labelled) => number) => points.filter((p) => predict(p) === p.label).length / points.length;

describe('AdaBoost with stumps agrees with scikit-learn, round by round', () => {
  // (the ring is left out here: its first cut is a tie between the two inputs, and scikit-learn breaks ties at random)
  test.each(Object.entries(fixture.adaboost).filter(([name]) => name !== 'circles'))('%s: the same stump, the same error and (half) the same weight in each of 12 rounds', (name, expected) => {
    const points = CLASS_DATASETS[name as ClassDatasetId].points;
    const run = runAdaBoost(points, 12);
    expect(run.stages).toHaveLength(12);
    run.stages.forEach((stage, round) => {
      expect(stage.error, `round ${round + 1}`).toBeCloseTo(expected.errors[round], 9);
      // scikit-learn's weight of a stump is ln((1 - error) / error); the textbook formula used here has a half in front
      expect(2 * stage.alpha, `round ${round + 1}`).toBeCloseTo(expected.weights[round], 9);
      expect(stage.feature).toBe(expected.stumps[round].feature);
      expect(stage.threshold).toBeCloseTo(expected.stumps[round].threshold, 5);
    });
    expected.stagedAccuracy.forEach((value, round) => {
      expect(accuracy(points, (p) => adaBoostPredict(run.stages, p, round + 1)), `after round ${round + 1}`).toBeCloseTo(value, 12);
    });
  });
});

describe('the ring, where two first cuts are equally good', () => {
  test('the first round has the same error and the same weight as in scikit-learn, whichever of the two cuts is taken', () => {
    const run = runAdaBoost(CLASS_DATASETS.circles.points, 12);
    expect(run.stages[0].error).toBeCloseTo(fixture.adaboost.circles.errors[0], 9);
    expect(2 * run.stages[0].alpha).toBeCloseTo(fixture.adaboost.circles.weights[0], 9);
  });
});

describe('one round by hand', () => {
  // five points on a line: groups 1 1 0 0 1. The best single cut (between 2 and 3) gets the last point wrong.
  const points: Labelled[] = [1, 2, 3, 4, 5].map((x, i) => ({ x, y: 0, label: [1, 1, 0, 0, 1][i] }));
  const run = runAdaBoost(points, 3);
  const first = run.stages[0];

  test('all the points start with the same weight, so the error of the first stump is the share of points it gets wrong', () => {
    expect(first).toMatchObject({ feature: 0, threshold: 2.5 });
    expect(first.error).toBeCloseTo(0.2, 12);
  });

  test('the say of the stump is half the logarithm of (right ÷ wrong)', () => {
    expect(first.alpha).toBeCloseTo(0.5 * Math.log(0.8 / 0.2), 12); // 0.693
  });

  test('afterwards the wrong point is heavier and the right ones lighter: the wrong point carries half of all the weight', () => {
    expect(sum(first.weights)).toBeCloseTo(1, 12);
    expect(first.weights[4]).toBeCloseTo(0.5, 12);
    for (const index of [0, 1, 2, 3]) expect(first.weights[index]).toBeCloseTo(0.125, 12);
  });

  test('the next stump takes care of the heavy point', () => {
    const second = run.stages[1];
    const answerForLast = points[4].x <= second.threshold ? second.leftSide : second.rightSide;
    expect(answerForLast).toBe(1);
  });

  test('the score is the sum of the stumps answers (+1 or -1), each times its say; its sign gives the group', () => {
    const p = points[4];
    const byHand = run.stages.reduce((total, stage) => total + stage.alpha * ((p.x <= stage.threshold ? stage.leftSide : stage.rightSide) === 1 ? 1 : -1), 0);
    expect(adaBoostScore(run.stages, p)).toBeCloseTo(byHand, 12);
    expect(adaBoostPredict(run.stages, p)).toBe(byHand > 0 ? 1 : 0);
    expect(adaBoostScore(run.stages, p, 1)).toBeCloseTo(-first.alpha, 12); // the first stump alone says "group 0" for it
  });
});

describe('when boosting stops early, and edge cases', () => {
  test('a stump that makes no mistake ends the run: nothing is left to repair', () => {
    const run = runAdaBoost(CLASS_DATASETS.blobs.points, 10);
    expect(run.stoppedBecause).toBe('perfect');
    expect(run.stages).toHaveLength(1);
    expect(run.stages[0].error).toBe(0);
    expect(Number.isFinite(run.stages[0].alpha)).toBe(true);
    expect(accuracy(CLASS_DATASETS.blobs.points, (p) => adaBoostPredict(run.stages, p))).toBe(1);
  });

  test('a stump that is no better than a coin flip is not added', () => {
    // the same place holds both groups: no cut can do better than chance
    const points: Labelled[] = [{ x: 3, y: 3, label: 0 }, { x: 3, y: 3, label: 1 }, { x: 3, y: 3, label: 0 }, { x: 3, y: 3, label: 1 }];
    const run = runAdaBoost(points, 5);
    expect(run.stoppedBecause).toBe('no-better-than-chance');
    expect(run.stages).toEqual([]);
    expect(adaBoostScore(run.stages, { x: 3, y: 3 })).toBe(0);
    expect(adaBoostPredict(run.stages, { x: 3, y: 3 })).toBe(0);
  });

  test('the weights of the points always add up to 1 and are never NaN, however many rounds are run', () => {
    for (const name of ['moons', 'circles', 'xor', 'overlap'] as const) {
      const run = runAdaBoost(CLASS_DATASETS[name].points, 50);
      for (const stage of run.stages) {
        expect(sum(stage.weights), name).toBeCloseTo(1, 9);
        expect(stage.weights.every((w) => Number.isFinite(w) && w >= 0)).toBe(true);
        expect(Number.isFinite(stage.alpha) && stage.error >= 0 && stage.error < 0.5).toBe(true);
      }
    }
  });

  test('more rounds get more of the training points right (a ring needs several stumps)', () => {
    const points = CLASS_DATASETS.circles.points;
    const run = runAdaBoost(points, 50);
    expect(accuracy(points, (p) => adaBoostPredict(run.stages, p, 1))).toBeLessThan(0.7);
    expect(accuracy(points, (p) => adaBoostPredict(run.stages, p))).toBe(1);
  });

  test('fewer than two groups, or no rounds, give no stumps', () => {
    expect(runAdaBoost([{ x: 1, y: 1, label: 0 }, { x: 2, y: 2, label: 0 }], 5).stages).toEqual([]);
    expect(runAdaBoost([], 5).stages).toEqual([]);
    expect(runAdaBoost(CLASS_DATASETS.moons.points, 0).stages).toEqual([]);
    expect(runAdaBoost(CLASS_DATASETS.moons.points, 2.6).stages).toHaveLength(3);
    expect(runAdaBoost(CLASS_DATASETS.moons.points, NaN).stages).toEqual([]);
  });
});
