// Decision trees for two inputs: a chain of yes/no questions of the form "is input 1 at most 4.2?".
// One builder serves trees for classes (Gini or entropy) and trees for numbers (variance).
// Tested node by node against scikit-learn's DecisionTreeClassifier and DecisionTreeRegressor (tests/ml/tree.test.ts).

import type { Labelled } from './classData';
import type { Point } from './linearRegression';

export type Criterion = 'gini' | 'entropy';

type NodeFacts = {
  /** every node has its own number; the root is 0 */
  id: number;
  /** 0 for the root, 1 for its children, and so on */
  depth: number;
  /** how many points arrive at this node */
  count: number;
  /** per class: how many of them (or their total weight, when weights are used). Empty for a tree for numbers. */
  classCounts: number[];
  /** what the node would answer: the biggest class (a tie goes to the lowest class number), or the mean of the numbers */
  value: number;
  /** how mixed the node is: Gini or entropy for classes, the variance for numbers. 0 means "all the same". */
  impurity: number;
};
export type TreeLeaf = NodeFacts & { kind: 'leaf' };
export type TreeSplit = NodeFacts & {
  kind: 'split';
  /** which input the question is about: 0 is x, 1 is y */
  feature: 0 | 1;
  /** the question is "input <= threshold". Yes goes left, no goes right. */
  threshold: number;
  /** how much less mixed the two children are than this node (weighted by their sizes) */
  gain: number;
  left: TreeNode;
  right: TreeNode;
};
export type TreeNode = TreeLeaf | TreeSplit;

export type TreeOptions = {
  /** the longest chain of questions; 0 gives a single leaf */
  maxDepth: number;
  /** no question may leave fewer points than this on one side */
  minSamplesLeaf?: number;
  criterion?: Criterion;
  /** one weight per point (for boosting): a heavy point counts like several points */
  weights?: number[];
  /** which inputs a node may ask about (for random forests); by default both */
  featureSubset?: (nodeId: number) => (0 | 1)[];
};

/** Gini impurity: 1 minus the sum of the squared shares. 0 for one class only; 0.5 for two classes half and half. */
export function gini(counts: number[]): number {
  const total = counts.reduce((sum, c) => sum + c, 0);
  if (total <= 0) return 0;
  return 1 - counts.reduce((sum, c) => sum + (c / total) ** 2, 0);
}

/** Entropy in bits: minus the sum of share × log2(share). 0 for one class only; 1 for two classes half and half. */
export function entropy(counts: number[]): number {
  const total = counts.reduce((sum, c) => sum + c, 0);
  if (total <= 0) return 0;
  let result = 0;
  for (const c of counts) if (c > 0) result -= (c / total) * Math.log2(c / total);
  return result;
}

/** What a builder needs to know about the answers: how to add one point to a running summary, and how to judge a summary. */
type Target<Summary> = {
  empty(): Summary;
  add(summary: Summary, index: number, sign: 1 | -1): void;
  weight(summary: Summary): number;
  impurity(summary: Summary): number;
  value(summary: Summary): number;
  classCounts(summary: Summary): number[];
};

function classTarget(labels: number[], classes: number, weights: number[] | undefined, criterion: Criterion): Target<number[]> {
  const mixed = criterion === 'entropy' ? entropy : gini;
  return {
    empty: () => new Array<number>(classes).fill(0),
    add: (summary, index, sign) => {
      summary[labels[index]] += sign * (weights ? weights[index] : 1);
    },
    weight: (summary) => summary.reduce((sum, c) => sum + c, 0),
    impurity: (summary) => mixed(summary.map((c) => Math.max(0, c))),
    value: (summary) => summary.reduce((best, c, k) => (c > summary[best] ? k : best), 0),
    classCounts: (summary) => summary.slice(),
  };
}

type Sums = { n: number; sum: number; squares: number };
function numberTarget(ys: number[]): Target<Sums> {
  return {
    empty: () => ({ n: 0, sum: 0, squares: 0 }),
    add: (summary, index, sign) => {
      summary.n += sign;
      summary.sum += sign * ys[index];
      summary.squares += sign * ys[index] ** 2;
    },
    weight: (summary) => summary.n,
    impurity: (summary) => (summary.n <= 0 ? 0 : Math.max(0, summary.squares / summary.n - (summary.sum / summary.n) ** 2)),
    value: (summary) => (summary.n <= 0 ? 0 : summary.sum / summary.n),
    classCounts: () => [],
  };
}

function build<Summary>(inputs: Point[], target: Target<Summary>, options: TreeOptions): TreeNode {
  const maxDepth = Number.isNaN(options.maxDepth) ? 0 : Math.max(0, Math.round(options.maxDepth));
  const minLeaf = Math.max(1, Math.round(options.minSamplesLeaf ?? 1));
  const pick = (index: number, feature: 0 | 1) => (feature === 0 ? inputs[index].x : inputs[index].y);
  let nextId = 0;

  function grow(indexes: number[], depth: number): TreeNode {
    const id = nextId++;
    const all = target.empty();
    for (const index of indexes) target.add(all, index, 1);
    const impurity = target.impurity(all);
    const facts: NodeFacts = { id, depth, count: indexes.length, classCounts: target.classCounts(all), value: target.value(all), impurity };
    const leaf: TreeLeaf = { ...facts, kind: 'leaf' };
    if (depth >= maxDepth || impurity <= 0 || indexes.length < 2 * minLeaf) return leaf;

    // try every place between two neighbouring values, for every allowed input, and keep the one with the biggest gain
    const totalWeight = target.weight(all);
    let best: { feature: 0 | 1; threshold: number; gain: number } | null = null;
    for (const feature of options.featureSubset ? options.featureSubset(id) : ([0, 1] as const)) {
      const sorted = indexes.slice().sort((a, b) => pick(a, feature) - pick(b, feature));
      const left = target.empty();
      const right = target.empty();
      for (const index of sorted) target.add(right, index, 1);
      for (let i = 0; i < sorted.length - 1; i++) {
        target.add(left, sorted[i], 1);
        target.add(right, sorted[i], -1);
        const here = pick(sorted[i], feature);
        const next = pick(sorted[i + 1], feature);
        if (here === next || i + 1 < minLeaf || sorted.length - i - 1 < minLeaf) continue;
        const leftWeight = target.weight(left);
        const gain = impurity - (leftWeight / totalWeight) * target.impurity(left) - ((totalWeight - leftWeight) / totalWeight) * target.impurity(right);
        if (!best || gain > best.gain + 1e-12) best = { feature, threshold: (here + next) / 2, gain };
      }
    }
    if (!best) return leaf; // no place to ask a question: all the points have the same inputs

    const { feature, threshold } = best;
    const goesLeft = indexes.filter((index) => pick(index, feature) <= threshold);
    const goesRight = indexes.filter((index) => pick(index, feature) > threshold);
    return { ...facts, kind: 'split', feature, threshold, gain: best.gain, left: grow(goesLeft, depth + 1), right: grow(goesRight, depth + 1) };
  }

  return grow(inputs.map((_, index) => index), 0);
}

/** Builds a tree that sorts points into `classes` groups. */
export function buildClassTree(points: Labelled[], classes: number, options: TreeOptions): TreeNode {
  return build(points, classTarget(points.map((p) => p.label), classes, options.weights, options.criterion ?? 'gini'), options);
}

/** Builds a tree that predicts a number: every leaf answers with the mean of the numbers that arrive there. */
export function buildRegressionTree(inputs: Point[], answers: number[], options: TreeOptions): TreeNode {
  return build(inputs, numberTarget(answers), options);
}

/** The leaf that a point ends in when it follows the answers down the tree. */
export function leafOf(node: TreeNode, p: Point): TreeLeaf {
  let current = node;
  while (current.kind === 'split') current = (current.feature === 0 ? p.x : p.y) <= current.threshold ? current.left : current.right;
  return current;
}

/** The answer of the tree for a point: a class number, or a number. */
export function predictTree(node: TreeNode, p: Point): number {
  return leafOf(node, p).value;
}

/** The longest chain of questions in the tree (0 for a single leaf). */
export function treeDepth(node: TreeNode): number {
  return node.kind === 'leaf' ? 0 : 1 + Math.max(treeDepth(node.left), treeDepth(node.right));
}

export function leafCount(node: TreeNode): number {
  return node.kind === 'leaf' ? 1 : leafCount(node.left) + leafCount(node.right);
}
