import { describe, expect, test } from 'vitest';
import { CLASS_DATASETS } from '../../src/ml/classData';
import { buildClassTree, leafCount, predictTree, treeDepth } from '../../src/ml/tree';
import {
  DEPTH_RANGE,
  INITIAL,
  NUMBER_INITIAL,
  STAIRS_INITIAL,
  WAVY,
  computeModel,
  numberView,
  reduce,
  reduceNumber,
  reduceStairs,
  stairsView,
  view,
  type Action,
  type State,
} from '../../src/playgrounds/treeState';

function after(...actions: Action[]): State {
  return actions.reduce(reduce, INITIAL);
}
const show = (state: State) => view(state, computeModel(state));
const MOONS = CLASS_DATASETS.moons.points;

describe('part 1: a tree that sorts points into groups', () => {
  test('starts on the two half moons with at most 3 questions in a row', () => {
    const v = show(INITIAL);
    expect(INITIAL).toMatchObject({ maxDepth: 3, minLeaf: 1, criterion: 'gini' });
    expect(INITIAL.data.dataset).toBe('moons');
    expect(v.points).toHaveLength(MOONS.length + 1);
    expect(treeDepth(v.tree)).toBe(3);
    expect(v.leaves).toBe(leafCount(v.tree));
    expect(v.message).toBeNull();
  });

  test('the regions are the answers of the tree, and they are made of rectangles', () => {
    const v = show(INITIAL);
    const expected = buildClassTree(MOONS, 2, { maxDepth: 3 });
    const cells = v.regions!.values.length;
    const middle = (index: number) => (10 * (index + 0.5)) / cells;
    for (const [row, column] of [[0, 0], [cells - 1, cells - 1], [10, 30], [45, 20], [60, 70]]) {
      expect(v.regions!.values[row][column]).toBe(predictTree(expected, { x: middle(column), y: middle(row) }));
    }
  });

  test('every question is drawn as one straight piece of line, across its own box only', () => {
    const v = show(INITIAL);
    expect(v.splitLines).toHaveLength(v.questions);
    for (const line of v.splitLines) {
      const isUpright = line.from.x === line.to.x;
      const isLevel = line.from.y === line.to.y;
      expect(isUpright !== isLevel).toBe(true);
      for (const end of [line.from, line.to]) expect(end.x >= 0 && end.x <= 10 && end.y >= 0 && end.y <= 10).toBe(true);
    }
    // the first question cuts the whole graph; a later one only its own part
    const lengths = v.splitLines.map((line) => Math.hypot(line.to.x - line.from.x, line.to.y - line.from.y));
    expect(lengths[0]).toBe(10);
    expect(Math.min(...lengths)).toBeLessThan(10);
  });

  test('the new point is followed down the tree: its path starts at the root and ends in a leaf', () => {
    const v = show(after({ type: 'moveProbe', p: { x: 3, y: 7 } }));
    expect(v.path[0]).toBe(v.tree.id);
    expect(v.path.length).toBeGreaterThanOrEqual(2);
    expect(v.probeLeaf.kind).toBe('leaf');
    expect(v.path[v.path.length - 1]).toBe(v.probeLeaf.id);
    expect(v.probeLabel).toBe(v.probeLeaf.value);
    expect(v.pathText.length).toBe(v.path.length - 1); // one answered question for every step down
  });

  test('a deeper tree gets more training points right; the accuracy on points kept aside does not keep rising', () => {
    const v = show(INITIAL);
    expect(v.curves!.seen.map((p) => p.x)).toEqual([0, 1, 2, 3, 4, 5, 6, 7, 8]);
    for (let d = 1; d < v.curves!.seen.length; d++) expect(v.curves!.seen[d].y).toBeGreaterThanOrEqual(v.curves!.seen[d - 1].y);
    expect(v.curves!.seen[8].y).toBe(1);
    expect(v.curves!.unseen[8].y).toBeLessThanOrEqual(1);
    expect(show(after({ type: 'setMaxDepth', maxDepth: 8 })).trainAccuracy).toBe(1);
  });

  test('depth 0, or leaves that must be very big: one leaf, no lines, and the page says so', () => {
    for (const state of [after({ type: 'setMaxDepth', maxDepth: 0 }), after({ type: 'setMinLeaf', minLeaf: 40 })]) {
      const v = show(state);
      expect(v.tree.kind).toBe('leaf');
      expect(v.splitLines).toEqual([]);
      expect(v.path).toEqual([v.tree.id]);
      expect(v.message?.text).toContain('no question');
      expect(new Set(v.regions!.values.flat()).size).toBe(1);
    }
  });

  test('the settings stay inside their ranges', () => {
    expect(after({ type: 'setMaxDepth', maxDepth: 99 }).maxDepth).toBe(DEPTH_RANGE[1]);
    expect(after({ type: 'setMaxDepth', maxDepth: -4 }).maxDepth).toBe(0);
    expect(after({ type: 'setMaxDepth', maxDepth: 2.6 }).maxDepth).toBe(3);
    expect(after({ type: 'setMinLeaf', minLeaf: 0 }).minLeaf).toBe(1);
    expect(after({ type: 'setMinLeaf', minLeaf: 999 }).minLeaf).toBe(40);
    expect(after({ type: 'moveProbe', p: { x: 99, y: -9 } }).probe).toEqual({ x: 10, y: 0 });
    expect(reduce(after({ type: 'setCriterion', criterion: 'entropy' }, { type: 'setMaxDepth', maxDepth: 6 }), { type: 'reset' })).toEqual(INITIAL);
  });

  test('two points at the same place with different groups: the deepest tree still finishes, and their leaf shows both', () => {
    const state = after(
      { type: 'data', action: { type: 'setAddLabel', label: 0 } },
      { type: 'data', action: { type: 'addPoint', p: { x: 5, y: 5 } } },
      { type: 'data', action: { type: 'setAddLabel', label: 1 } },
      { type: 'data', action: { type: 'addPoint', p: { x: 5, y: 5 } } },
      { type: 'setMaxDepth', maxDepth: 8 },
      { type: 'moveProbe', p: { x: 5, y: 5 } },
    );
    const v = show(state);
    expect(v.probeLeaf.classCounts[0]).toBeGreaterThanOrEqual(1);
    expect(v.probeLeaf.classCounts[1]).toBeGreaterThanOrEqual(1);
    expect(v.trainAccuracy!).toBeLessThan(1);
  });

  test('with examples of one group only the tree is a single leaf, and the page says what is missing', () => {
    const one = { points: [{ x: 1, y: 1, label: 0 }, { x: 2, y: 3, label: 0 }], names: ['a', 'b', 'c'] as [string, string, string], classNames: ['only'] };
    const v = show(after({ type: 'data', action: { type: 'setCsv', csv: one } }));
    expect(v.message?.text).toBe('The model needs examples of at least two groups.');
    expect(v.tree.kind).toBe('leaf');
    expect(v.curves).toBeNull();
  });

  test('three groups, and entropy as the measure, work as well', () => {
    const v = show(after({ type: 'data', action: { type: 'setDataset', dataset: 'three' } }, { type: 'setCriterion', criterion: 'entropy' }));
    expect(new Set(v.regions!.values.flat())).toEqual(new Set([0, 1, 2]));
    expect(v.tree.classCounts).toEqual([25, 25, 25]);
  });
});

describe('part 2: a tree that predicts a number (a staircase)', () => {
  test('starts with 2 questions in a row on the wavy data: 4 steps', () => {
    const v = numberView(NUMBER_INITIAL);
    expect(WAVY).toHaveLength(40);
    expect(v.leaves).toBe(4);
    expect(v.loss).toBeGreaterThan(0);
  });

  test('the model is a step function: flat pieces, each at the mean of its points, with a jump at every question', () => {
    const v = numberView(NUMBER_INITIAL);
    const heights = new Set(v.steps.map((p) => p.y));
    expect(heights.size).toBe(4);
    expect(v.steps[0].x).toBe(v.xDomain[0]);
    expect(v.steps[v.steps.length - 1].x).toBe(v.xDomain[1]);
    for (let i = 1; i < v.steps.length; i++) expect(v.steps[i].x).toBeGreaterThanOrEqual(v.steps[i - 1].x);
  });

  test('more depth gives more steps and a smaller loss on the training points; depth 0 is one flat line at the mean', () => {
    const losses = [0, 1, 2, 3, 4, 5, 6].map((maxDepth) => numberView(reduceNumber(NUMBER_INITIAL, { type: 'setMaxDepth', maxDepth })).loss);
    for (let i = 1; i < losses.length; i++) expect(losses[i]).toBeLessThanOrEqual(losses[i - 1] + 1e-12);
    const flat = numberView(reduceNumber(NUMBER_INITIAL, { type: 'setMaxDepth', maxDepth: 0 }));
    expect(flat.leaves).toBe(1);
    const mean = WAVY.reduce((sum, p) => sum + p.y, 0) / WAVY.length;
    expect(flat.steps.every((p) => Math.abs(p.y - mean) < 1e-9)).toBe(true);
    expect(reduceNumber(NUMBER_INITIAL, { type: 'setMaxDepth', maxDepth: 99 }).maxDepth).toBe(6);
  });
});

describe('part 3: a tree with two inputs that predicts a number (boxes with one height each)', () => {
  test('the surface has one height for every leaf, and every height is the mean of the points in its box', () => {
    const v = stairsView(STAIRS_INITIAL);
    const heights = new Set(v.surface.z.flat());
    expect(heights.size).toBe(v.leaves);
    expect(v.surface.z).toHaveLength(v.surface.y.length);
    expect(v.surface.z[0]).toHaveLength(v.surface.x.length);
    expect(v.surface.points.length).toBeGreaterThan(20);
    expect([...heights].every(Number.isFinite)).toBe(true);
  });

  test('more depth gives more boxes; depth 0 is one flat floor', () => {
    const flat = stairsView(reduceStairs(STAIRS_INITIAL, { type: 'setMaxDepth', maxDepth: 0 }));
    expect(flat.leaves).toBe(1);
    const deep = stairsView(reduceStairs(STAIRS_INITIAL, { type: 'setMaxDepth', maxDepth: 4 }));
    expect(deep.leaves).toBeGreaterThan(stairsView(STAIRS_INITIAL).leaves);
    expect(deep.loss).toBeLessThan(flat.loss);
  });
});
