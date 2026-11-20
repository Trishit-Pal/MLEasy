// Bagging and random forests: many decision trees, each grown on its own random sample of the points, voting together.
// The trees are random, so a forest cannot be compared with scikit-learn tree by tree; tests/ml/forest.test.ts
// compares how well it does on 300 fresh points.

import type { Labelled } from './classData';
import type { Point } from './linearRegression';
import { mulberry32 } from './rng';
import { buildClassTree, predictTree, type TreeNode } from './tree';

export const MAX_TREES = 100;

export type Forest = {
  trees: TreeNode[];
  /** samples[t] holds the numbers of the points that tree t was grown on (some appear several times, some not at all) */
  samples: number[][];
  classes: number;
};

export type ForestOptions = {
  trees: number;
  maxDepth: number;
  /** how many inputs a tree may look at for each question: 2 is plain bagging, 1 is a random forest */
  featuresPerSplit: 1 | 2;
  seed: number;
};

/** A bootstrap sample: n draws from the numbers 0 to n - 1, where a number can be drawn again. */
export function bootstrapIndexes(n: number, rand: () => number): number[] {
  return Array.from({ length: n }, () => Math.min(n - 1, Math.floor(rand() * n)));
}

export function buildForest(points: Labelled[], classes: number, options: ForestOptions): Forest {
  const count = Math.min(MAX_TREES, Math.max(1, Number.isFinite(options.trees) ? Math.round(options.trees) : 1));
  const rand = mulberry32(options.seed);
  const trees: TreeNode[] = [];
  const samples: number[][] = [];
  for (let t = 0; t < count; t++) {
    const sample = bootstrapIndexes(points.length, rand);
    // a random forest lets each question look at one randomly chosen input only, so that the trees differ more
    const featureSubset = options.featuresPerSplit === 1 ? () => [rand() < 0.5 ? 0 : 1] as (0 | 1)[] : undefined;
    trees.push(buildClassTree(sample.map((index) => points[index]), classes, { maxDepth: options.maxDepth, featureSubset }));
    samples.push(sample);
  }
  return { trees, samples, classes };
}

/** How many of the first `upTo` trees (by default all) vote for each group. */
export function forestVotes(forest: Forest, p: Point, upTo = forest.trees.length): number[] {
  const votes = new Array<number>(forest.classes).fill(0);
  const used = Math.min(forest.trees.length, Math.max(0, upTo));
  for (let t = 0; t < used; t++) votes[predictTree(forest.trees[t], p)]++;
  return votes;
}

const winner = (votes: number[]) => votes.reduce((best, value, group) => (value > votes[best] ? group : best), 0);

/** The group with the most votes. A tie goes to the lower group number. */
export function predictForest(forest: Forest, p: Point, upTo = forest.trees.length): number {
  return winner(forestVotes(forest, p, upTo));
}

/**
 * The out-of-bag score: every point is judged only by the trees that did not have it in their sample,
 * so it is a fair test without keeping any points aside. Points that every tree saw are left out.
 * Returns null when no point can be judged.
 */
export function outOfBagAccuracy(forest: Forest, points: Labelled[], upTo = forest.trees.length): number | null {
  const used = Math.min(forest.trees.length, Math.max(0, upTo));
  const seen = forest.samples.slice(0, used).map((sample) => new Set(sample));
  let judged = 0;
  let right = 0;
  points.forEach((p, index) => {
    const votes = new Array<number>(forest.classes).fill(0);
    let voters = 0;
    for (let t = 0; t < used; t++) {
      if (seen[t].has(index)) continue;
      votes[predictTree(forest.trees[t], p)]++;
      voters++;
    }
    if (voters === 0) return;
    judged++;
    if (winner(votes) === p.label) right++;
  });
  return judged === 0 ? null : right / judged;
}

/** The out-of-bag score of the first 1, 2, 3, ... trees: entry m - 1 belongs to a forest of m trees. */
export function outOfBagCurve(forest: Forest, points: Labelled[]): (number | null)[] {
  const votes = points.map(() => new Array<number>(forest.classes).fill(0));
  const voters = points.map(() => 0);
  return forest.trees.map((tree, t) => {
    const seen = new Set(forest.samples[t]);
    points.forEach((p, index) => {
      if (seen.has(index)) return;
      votes[index][predictTree(tree, p)]++;
      voters[index]++;
    });
    const judged = voters.filter((count) => count > 0).length;
    const right = points.filter((p, index) => voters[index] > 0 && winner(votes[index]) === p.label).length;
    return judged === 0 ? null : right / judged;
  });
}
