import { describe, expect, test } from 'vitest';
import { adaBoostPredict, runAdaBoost } from '../../src/ml/adaboost';
import { CLASS_DATASETS } from '../../src/ml/classData';
import { INITIAL, ROUNDS_RANGE, computeRun, reduce, view, type Action, type State } from '../../src/playgrounds/adaboostState';
import * as adaboost from '../../src/playgrounds/adaboostState';

function after(...actions: Action[]): State {
  return actions.reduce(reduce, INITIAL);
}
const show = (state: State) => view(state, computeRun(state));
const MOONS = CLASS_DATASETS.moons.points;
const sum = (values: number[]) => values.reduce((total, v) => total + v, 0);

describe('the AdaBoost playground', () => {
  test('starts on the two half moons with 10 rounds, showing the last round', () => {
    const v = show(INITIAL);
    expect(INITIAL.rounds).toBe(10);
    expect(INITIAL.data.dataset).toBe('moons');
    expect(v.points).toHaveLength(MOONS.length);
    expect(v.step).toBe(10);
    expect(v.lastStep).toBe(10);
    expect(v.rows).toHaveLength(10);
    expect(v.message).toBeNull();
  });

  test('before the first round there is no model: no regions, no line, and every point has the same weight', () => {
    const v = show(after({ type: 'setStepIndex', i: 0 }));
    expect(v.step).toBe(0);
    expect(v.regions).toBeNull();
    expect(v.stumpLine).toBeNull();
    expect(v.rows).toEqual([]);
    expect(v.trainAccuracy).toBeNull();
    expect(new Set(v.weightBars.map((bar) => bar.height)).size).toBe(1);
    expect(v.points.some((p) => p.ring)).toBe(false);
  });

  test('after round 1 the points that the first stump got wrong are the heavy ones, and they carry a ring', () => {
    const v = show(after({ type: 'setStepIndex', i: 1 }));
    const run = runAdaBoost(MOONS, 10);
    const first = run.stages[0];
    const wrong = MOONS.map((p) => ((first.feature === 0 ? p.x : p.y) <= first.threshold ? first.leftSide : first.rightSide) !== p.label);
    expect(v.points.map((p) => Boolean(p.ring))).toEqual(wrong);
    expect(sum(v.weightBars.map((bar) => bar.height))).toBeCloseTo(1, 9);
    expect(v.rows[0].error).toBeCloseTo(0.15, 9);
    expect(v.rows[0].alpha).toBeCloseTo(0.5 * Math.log(0.85 / 0.15), 9);
  });

  test('the line of the newest stump crosses the whole graph, upright or level, at its threshold', () => {
    const v = show(after({ type: 'setStepIndex', i: 1 }));
    const [from, to] = v.stumpLine!;
    expect(from.y).toBe(to.y); // the first stump asks about the second input: a level line
    expect(from.y).toBeCloseTo(4.6, 1);
    expect([from.x, to.x]).toEqual([0, 10]);
  });

  test('the regions are the weighted vote of the stumps so far', () => {
    const state = after({ type: 'setStepIndex', i: 5 });
    const v = show(state);
    const run = runAdaBoost(MOONS, 10);
    const cells = v.regions!.values.length;
    const middle = (index: number) => (10 * (index + 0.5)) / cells;
    for (const [row, column] of [[0, 0], [cells - 1, cells - 1], [20, 50], [50, 20]]) {
      expect(v.regions!.values[row][column]).toBe(adaBoostPredict(run.stages, { x: middle(column), y: middle(row) }, 5));
    }
    expect(v.trainAccuracy).toBeCloseTo(MOONS.filter((p) => adaBoostPredict(run.stages, p, 5) === p.label).length / MOONS.length, 12);
  });

  test('the error curve has one point for every round: the share of training points that the model so far gets wrong', () => {
    const v = show(INITIAL);
    expect(v.errorCurve.map((p) => p.x)).toEqual([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
    expect(v.errorCurve[0].y).toBeCloseTo(0.15, 9);
    expect(v.errorCurve.every((p) => p.y >= 0 && p.y <= 0.5)).toBe(true);
  });

  test('groups that one question separates: boosting stops after one round and the page says why', () => {
    const v = show(after({ type: 'data', action: { type: 'setDataset', dataset: 'blobs' } }));
    expect(v.lastStep).toBe(1);
    expect(v.message?.text).toContain('made no mistake');
    expect(v.trainAccuracy).toBe(1);
  });

  test('the rounds stay between 1 and 50; changing the rounds or the data shows the last round again', () => {
    expect(after({ type: 'setRounds', rounds: 0 }).rounds).toBe(ROUNDS_RANGE[0]);
    expect(after({ type: 'setRounds', rounds: 999 }).rounds).toBe(ROUNDS_RANGE[1]);
    expect(after({ type: 'setRounds', rounds: 7.4 }).rounds).toBe(7);
    expect(show(after({ type: 'setStepIndex', i: 2 }, { type: 'setRounds', rounds: 30 })).step).toBe(30);
    expect(show(after({ type: 'setStepIndex', i: 2 }, { type: 'data', action: { type: 'addPoint', p: { x: 5, y: 5 } } })).step).toBe(10);
    expect(show(after({ type: 'setStepIndex', i: 999 })).step).toBe(10);
    expect(reduce(after({ type: 'setRounds', rounds: 30 }), { type: 'reset' })).toEqual(INITIAL);
  });

  test('with 50 rounds on every two-group dataset, all the numbers handed to the page are finite', () => {
    for (const dataset of ['moons', 'overlap', 'circles', 'xor', 'blobs'] as const) {
      const v = show(after({ type: 'data', action: { type: 'setDataset', dataset } }, { type: 'setRounds', rounds: 50 }));
      const numbers = [...v.weightBars.map((bar) => bar.height), ...v.rows.flatMap((row) => [row.error, row.alpha, row.threshold]), ...v.errorCurve.map((p) => p.y)];
      expect(numbers.every(Number.isFinite), dataset).toBe(true);
    }
  });

  test('with examples of one group only there are no rounds, and the page says what is missing', () => {
    const one = { points: [{ x: 1, y: 1, label: 0 }, { x: 2, y: 3, label: 0 }], names: ['a', 'b', 'c'] as [string, string, string], classNames: ['only'] };
    const v = show(after({ type: 'data', action: { type: 'setCsv', csv: one } }));
    expect(v.message?.text).toBe('The model needs examples of at least two groups.');
    expect(v.lastStep).toBe(0);
    expect(v.regions).toBeNull();
    expect(v.rows).toEqual([]);
  });
});

describe('AdaBoost on this page works with two groups only', () => {
  const threeGroups = {
    points: CLASS_DATASETS.three.points,
    names: ['a', 'b', 'kind'] as [string, string, string],
    classNames: ['cat', 'dog', 'bird'],
  };
  const state = adaboost.reduce(adaboost.INITIAL, { type: 'data', action: { type: 'setCsv', csv: threeGroups } });
  const shown = adaboost.view(state, adaboost.computeRun(state));

  test('a file with three groups is not quietly turned into two: there is no model, and the page says why', () => {
    expect(shown.message?.text).toBe('AdaBoost on this page works with exactly two groups. This data has 3 groups.');
    expect(shown.lastStep).toBe(0);
    expect(shown.regions).toBeNull();
    expect(shown.rows).toEqual([]);
    expect(shown.trainAccuracy).toBeNull();
  });

  test('the points are still drawn, so the learner sees their data', () => {
    expect(shown.points).toHaveLength(CLASS_DATASETS.three.points.length);
    expect(new Set(shown.points.map((p) => p.series)).size).toBe(3);
  });
});
