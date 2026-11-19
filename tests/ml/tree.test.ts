import { describe, expect, test } from 'vitest';
import wavy from '../../src/data/datasets/wavy.json';
import { CLASS_DATASETS, type ClassDatasetId, type Labelled } from '../../src/ml/classData';
import { buildClassTree, buildRegressionTree, entropy, gini, leafCount, leafOf, predictTree, treeDepth, type Criterion, type TreeNode } from '../../src/ml/tree';
import fixture from '../fixtures/trees.json';

type Expected = { count: number; classCounts?: number[]; value?: number; feature?: number; threshold?: number; left?: Expected; right?: Expected };

/** Walks our tree and scikit-learn's tree together and collects every difference. */
function differences(ours: TreeNode, theirs: Expected, path = 'root'): string[] {
  const found: string[] = [];
  if (ours.count !== theirs.count) found.push(`${path}: count ${ours.count} vs ${theirs.count}`);
  if (theirs.classCounts && ours.classCounts.join() !== theirs.classCounts.join()) found.push(`${path}: classes ${ours.classCounts} vs ${theirs.classCounts}`);
  if (theirs.value !== undefined && Math.abs(ours.value - theirs.value) > 1e-9) found.push(`${path}: value ${ours.value} vs ${theirs.value}`);
  const theyAreSplit = theirs.feature !== undefined;
  if ((ours.kind === 'split') !== theyAreSplit) return [...found, `${path}: ${ours.kind} vs ${theyAreSplit ? 'split' : 'leaf'}`];
  if (ours.kind === 'split') {
    if (ours.feature !== theirs.feature || Math.abs(ours.threshold - theirs.threshold!) > 1e-5) {
      // Two different questions can be equally good (a tie). scikit-learn then picks one at random; we take the first input.
      // The questions count as the same when they cut the node into the same two groups of class counts.
      const sides = (a: number[], b: number[]) => [a.join(), b.join()].sort().join(' | ');
      const isTie = theirs.left!.classCounts && sides(ours.left.classCounts, ours.right.classCounts) === sides(theirs.left!.classCounts, theirs.right!.classCounts!);
      if (isTie) return found; // below a tie the two trees may differ in detail; the accuracy check still covers them
      found.push(`${path}: split x${ours.feature} <= ${ours.threshold} vs x${theirs.feature} <= ${theirs.threshold}`);
    }
    found.push(...differences(ours.left, theirs.left!, `${path}.L`), ...differences(ours.right, theirs.right!, `${path}.R`));
  }
  return found;
}

describe('how mixed a group of points is', () => {
  test('Gini: 0 for one class only, 0.5 for two classes half and half', () => {
    expect(gini([10, 0])).toBe(0);
    expect(gini([5, 5])).toBe(0.5);
    expect(gini([6, 2])).toBeCloseTo(1 - 0.75 ** 2 - 0.25 ** 2, 12); // 0.375
    expect(gini([4, 4, 4])).toBeCloseTo(2 / 3, 12);
    expect(gini([0, 0])).toBe(0);
  });

  test('entropy: 0 for one class only, 1 for two classes half and half', () => {
    expect(entropy([10, 0])).toBe(0);
    expect(entropy([5, 5])).toBe(1);
    expect(entropy([6, 2])).toBeCloseTo(0.8113, 4);
    expect(entropy([0, 0])).toBe(0);
  });
});

describe('a tree for classes agrees with scikit-learn, node by node', () => {
  test.each(fixture.classification.map((c) => [`${c.dataset}, depth ${c.max_depth ?? 'no limit'}${'min_samples_leaf' in c ? `, at least ${c.min_samples_leaf} per leaf` : ''}${'criterion' in c ? ', entropy' : ''}`, c] as const))(
    '%s',
    (_, expected) => {
      const dataset = CLASS_DATASETS[expected.dataset as ClassDatasetId];
      const tree = buildClassTree(dataset.points, dataset.classes, {
        maxDepth: expected.max_depth ?? Infinity,
        minSamplesLeaf: 'min_samples_leaf' in expected ? (expected.min_samples_leaf as number) : 1,
        criterion: ('criterion' in expected ? expected.criterion : 'gini') as Criterion,
      });
      expect(differences(tree, expected.tree as Expected)).toEqual([]);
      const right = dataset.points.filter((p) => predictTree(tree, p) === p.label).length / dataset.points.length;
      expect(right).toBeCloseTo(expected.accuracy, 12);
    },
  );
});

describe('a tree for numbers agrees with scikit-learn', () => {
  const xs = wavy.map((p) => ({ x: p.x, y: 0 }));
  const ys = wavy.map((p) => p.y);

  test.each(fixture.regression.map((c) => [c.max_depth, c] as const))('depth %i', (depth, expected) => {
    const tree = buildRegressionTree(xs, ys, { maxDepth: depth });
    expect(differences(tree, expected.tree as Expected)).toEqual([]);
    expected.predictions.forEach((value, i) => expect(predictTree(tree, xs[i])).toBeCloseTo(value, 9));
  });
});

describe('a small example by hand', () => {
  // x:      1  2  3  |  6  7  8
  // class:  0  0  0  |  1  1  1      -> one question, "x <= 4.5", sorts everything
  const points: Labelled[] = [1, 2, 3, 6, 7, 8].map((x, i) => ({ x, y: 0, label: i < 3 ? 0 : 1 }));
  const tree = buildClassTree(points, 2, { maxDepth: 3 });

  test('the first question is asked half-way between the two groups, and both answers are pure', () => {
    expect(tree).toMatchObject({ kind: 'split', feature: 0, threshold: 4.5, count: 6, classCounts: [3, 3], impurity: 0.5 });
    if (tree.kind !== 'split') throw new Error('expected a split');
    expect(tree.gain).toBeCloseTo(0.5, 12); // from 0.5 down to 0 on both sides
    expect(tree.left).toMatchObject({ kind: 'leaf', classCounts: [3, 0], value: 0, impurity: 0 });
    expect(tree.right).toMatchObject({ kind: 'leaf', classCounts: [0, 3], value: 1, impurity: 0 });
  });

  test('a pure group is never split again, so the tree is smaller than the depth allows', () => {
    expect(treeDepth(tree)).toBe(1);
    expect(leafCount(tree)).toBe(2);
  });

  test('a new point follows the answers down to a leaf', () => {
    expect(predictTree(tree, { x: 4, y: 0 })).toBe(0);
    expect(predictTree(tree, { x: 5, y: 0 })).toBe(1);
    expect(leafOf(tree, { x: 5, y: 0 })).toBe(tree.kind === 'split' ? tree.right : tree);
  });

  test('every node has its own number, the root is number 0, and a child is one level deeper than its parent', () => {
    const big = buildClassTree(CLASS_DATASETS.moons.points, 2, { maxDepth: 4 });
    const seen: number[] = [];
    const walk = (node: TreeNode, depth: number) => {
      seen.push(node.id);
      expect(node.depth).toBe(depth);
      if (node.kind === 'split') {
        walk(node.left, depth + 1);
        walk(node.right, depth + 1);
      }
    };
    walk(big, 0);
    expect(big.id).toBe(0);
    expect(new Set(seen).size).toBe(seen.length);
  });
});

describe('edge cases: the tree stops instead of failing', () => {
  test('every point in one class: a single leaf', () => {
    const tree = buildClassTree([{ x: 1, y: 1, label: 0 }, { x: 5, y: 5, label: 0 }], 2, { maxDepth: 5 });
    expect(tree).toMatchObject({ kind: 'leaf', classCounts: [2, 0], value: 0, impurity: 0 });
  });

  test('all points at the same place with different classes: a single leaf that shows both counts', () => {
    const tree = buildClassTree([{ x: 3, y: 3, label: 0 }, { x: 3, y: 3, label: 1 }, { x: 3, y: 3, label: 1 }], 2, { maxDepth: 8 });
    expect(tree).toMatchObject({ kind: 'leaf', classCounts: [1, 2], value: 1 });
    expect(tree.impurity).toBeCloseTo(4 / 9, 12);
  });

  test('two points with identical inputs and different classes inside bigger data: depth 8 finishes, and their leaf keeps both', () => {
    const points = [...CLASS_DATASETS.overlap.points, { x: 5, y: 5, label: 0 }, { x: 5, y: 5, label: 1 }];
    const tree = buildClassTree(points, 2, { maxDepth: 8 });
    const leaf = leafOf(tree, { x: 5, y: 5 });
    expect(leaf.classCounts[0]).toBeGreaterThanOrEqual(1);
    expect(leaf.classCounts[1]).toBeGreaterThanOrEqual(1);
    expect(treeDepth(tree)).toBeLessThanOrEqual(8);
  });

  test('depth 0, or leaves that must be bigger than half the data: one leaf with the majority class', () => {
    const points = CLASS_DATASETS.three.points;
    expect(buildClassTree(points, 3, { maxDepth: 0 }).kind).toBe('leaf');
    const tree = buildClassTree(points, 3, { maxDepth: 5, minSamplesLeaf: 40 });
    expect(tree.kind).toBe('leaf');
    expect(tree.count).toBe(75);
    expect(tree.value).toBe(0); // three classes of 25 each: the tie goes to the lowest class number
  });

  test('no points at all: an empty leaf, and nothing is NaN', () => {
    const tree = buildClassTree([], 2, { maxDepth: 3 });
    expect(tree).toMatchObject({ kind: 'leaf', count: 0, classCounts: [0, 0], value: 0, impurity: 0 });
    const numbers = buildRegressionTree([], [], { maxDepth: 3 });
    expect(numbers).toMatchObject({ kind: 'leaf', count: 0, value: 0, impurity: 0 });
  });

  test('odd settings are made safe', () => {
    const points = CLASS_DATASETS.overlap.points;
    expect(buildClassTree(points, 2, { maxDepth: -3 }).kind).toBe('leaf');
    expect(buildClassTree(points, 2, { maxDepth: NaN }).kind).toBe('leaf');
    expect(treeDepth(buildClassTree(points, 2, { maxDepth: 2.7 }))).toBeLessThanOrEqual(3);
    expect(buildClassTree(points, 2, { maxDepth: 2, minSamplesLeaf: 0 }).kind).toBe('split');
  });
});

describe('weights (used by boosting): a heavy point counts like several points', () => {
  const points: Labelled[] = [
    { x: 1, y: 0, label: 0 },
    { x: 2, y: 0, label: 1 },
    { x: 3, y: 0, label: 0 },
    { x: 4, y: 0, label: 1 },
  ];

  test('with equal weights the tree is the same as without weights', () => {
    const plain = buildClassTree(points, 2, { maxDepth: 1 });
    const equal = buildClassTree(points, 2, { maxDepth: 1, weights: [0.25, 0.25, 0.25, 0.25] });
    expect(equal.kind).toBe(plain.kind);
    if (plain.kind === 'split' && equal.kind === 'split') expect(equal.threshold).toBe(plain.threshold);
  });

  test('making one point very heavy moves the question so that this point is sorted right', () => {
    const tree = buildClassTree(points, 2, { maxDepth: 1, weights: [0.05, 0.05, 0.85, 0.05] });
    expect(predictTree(tree, points[2])).toBe(0);
    expect(tree.classCounts[0]).toBeCloseTo(0.9, 12); // the weights of class 0, not the number of points
  });
});
