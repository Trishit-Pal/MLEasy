import { describe, expect, test } from 'vitest';
import { CLASS_DATASETS } from '../../src/ml/classData';
import { forestVotes, predictForest } from '../../src/ml/forest';
import { INITIAL, THUMB_COUNT, TREES_RANGE, computeForest, computeModel, reduce, view, type Action, type State } from '../../src/playgrounds/forestState';
import * as forest from '../../src/playgrounds/forestState';

function after(...actions: Action[]): State {
  return actions.reduce(reduce, INITIAL);
}
const show = (state: State) => {
  const forest = computeForest(state);
  return view(state, forest, computeModel(state, forest));
};
const MOONS = CLASS_DATASETS.moons.points;

describe('the forest playground', () => {
  test('starts on the two half moons with 25 trees, each question looking at one random input', () => {
    const v = show(INITIAL);
    expect(INITIAL).toMatchObject({ trees: 25, featuresPerSplit: 1, seed: 1 });
    expect(v.points).toHaveLength(MOONS.length + 1);
    expect(v.message).toBeNull();
    expect(v.votes!.reduce((sum, value) => sum + value, 0)).toBe(25);
  });

  test('the forest is always grown with 100 trees, and the slider only chooses how many of them vote', () => {
    const forest = computeForest(INITIAL);
    expect(forest.trees).toHaveLength(100);
    const v = show(after({ type: 'setTrees', trees: 7 }));
    expect(v.votes).toEqual(forestVotes(forest, INITIAL.probe, 7));
    expect(v.probeLabel).toBe(predictForest(forest, INITIAL.probe, 7));
    expect(computeForest(after({ type: 'setTrees', trees: 7 })).samples).toEqual(forest.samples);
  });

  test('the regions are the votes of the trees that are switched on', () => {
    const state = after({ type: 'setTrees', trees: 9 });
    const forest = computeForest(state);
    const v = show(state);
    const cells = v.regions!.values.length;
    const middle = (index: number) => (10 * (index + 0.5)) / cells;
    for (const [row, column] of [[0, 0], [cells - 1, cells - 1], [20, 50], [50, 20]]) {
      expect(v.regions!.values[row][column]).toBe(predictForest(forest, { x: middle(column), y: middle(row) }, 9));
    }
  });

  test('the first few single trees are shown as small pictures, never more than there are trees', () => {
    expect(show(INITIAL).thumbs).toHaveLength(THUMB_COUNT);
    expect(show(after({ type: 'setTrees', trees: 2 })).thumbs).toHaveLength(2);
    const thumb = show(INITIAL).thumbs[0];
    expect(thumb.length).toBe(thumb[0].length);
    expect(thumb.flat().every((value) => value === 0 || value === 1)).toBe(true);
    // the single trees are not all the same picture
    const pictures = show(INITIAL).thumbs.map((grid) => grid.flat().join(''));
    expect(new Set(pictures).size).toBeGreaterThan(1);
  });

  test('the out-of-bag curve has one value for every number of trees that can be judged, all between 0 and 1', () => {
    const v = show(INITIAL);
    expect(v.oobCurve.length).toBeGreaterThan(90);
    expect(v.oobCurve.length).toBeLessThanOrEqual(100);
    for (const p of v.oobCurve) expect(p.y >= 0 && p.y <= 1 && Number.isInteger(p.x) && p.x >= 1 && p.x <= 100).toBe(true);
    expect(v.oob).toBe(v.oobCurve.find((p) => p.x === 25)!.y);
  });

  test('"new random trees" gives another forest; the settings stay inside their ranges', () => {
    const again = after({ type: 'newTrees' });
    expect(again.seed).toBe(INITIAL.seed + 1);
    expect(computeForest(again).samples).not.toEqual(computeForest(INITIAL).samples);
    expect(after({ type: 'setTrees', trees: 0 }).trees).toBe(TREES_RANGE[0]);
    expect(after({ type: 'setTrees', trees: 9999 }).trees).toBe(TREES_RANGE[1]);
    expect(after({ type: 'setTrees', trees: 12.4 }).trees).toBe(12);
    expect(after({ type: 'setMaxDepth', maxDepth: 0 }).maxDepth).toBe(1);
    expect(after({ type: 'setMaxDepth', maxDepth: 99 }).maxDepth).toBe(8);
    expect(after({ type: 'setFeatures', featuresPerSplit: 2 }).featuresPerSplit).toBe(2);
    expect(after({ type: 'moveProbe', p: { x: -4, y: 40 } }).probe).toEqual({ x: 0, y: 10 });
    expect(reduce(after({ type: 'newTrees' }, { type: 'setTrees', trees: 3 }), { type: 'reset' })).toEqual(INITIAL);
  });

  test('moving the new point or the number of trees does not grow the forest again', () => {
    const forest = computeForest(INITIAL);
    expect(computeForest(after({ type: 'moveProbe', p: { x: 1, y: 1 } })).samples).toEqual(forest.samples);
    expect(computeForest(after({ type: 'setMaxDepth', maxDepth: 2 })).trees[0]).not.toEqual(forest.trees[0]);
  });

  test('three groups work; with examples of one group only the page says what is missing', () => {
    const three = show(after({ type: 'data', action: { type: 'setDataset', dataset: 'three' } }));
    expect(three.votes).toHaveLength(3);
    expect(new Set(three.regions!.values.flat())).toEqual(new Set([0, 1, 2]));

    const one = { points: [{ x: 1, y: 1, label: 0 }, { x: 2, y: 3, label: 0 }], names: ['a', 'b', 'c'] as [string, string, string], classNames: ['only'] };
    const v = show(after({ type: 'data', action: { type: 'setCsv', csv: one } }));
    expect(v.message?.text).toBe('The model needs examples of at least two groups.');
    expect(v.regions).toBeNull();
    expect(v.votes).toBeNull();
    expect(v.thumbs).toEqual([]);
    expect(v.oobCurve).toEqual([]);
  });

  test('with 1 tree and with 100 trees every number on the page is finite', () => {
    for (const trees of TREES_RANGE) {
      const v = show(after({ type: 'setTrees', trees }));
      expect([v.trainAccuracy!, ...(v.oob === null ? [] : [v.oob]), ...v.votes!].every(Number.isFinite), `${trees} trees`).toBe(true);
    }
  });
});

const within = (value: number, [low, high]: [number, number]) => value >= low && value <= high;

describe('curves stay inside their graph', () => {
  test('random forest: on the four corners with small trees the out-of-bag score falls below 0.5, and the axis still holds it', () => {
    const state = [
      { type: 'data', action: { type: 'setDataset', dataset: 'xor' } },
      { type: 'setMaxDepth', maxDepth: 2 },
    ].reduce((s, action) => forest.reduce(s, action as forest.Action), forest.INITIAL);
    const grown = forest.computeForest(state);
    const curve = forest.computeModel(state, grown).oobCurve;
    expect(Math.min(...curve.map((p) => p.y))).toBeLessThan(0.5);
    for (const p of curve) expect(within(p.y, forest.OOB_AXIS)).toBe(true);
    expect(forest.OOB_AXIS[0]).toBe(0);
  });
});
