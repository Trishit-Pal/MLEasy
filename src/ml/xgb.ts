// The two ideas that XGBoost and LightGBM add to gradient boosting for a number (squared error):
//   lambda: a leaf answers with  sum of its errors ÷ (count + lambda)  instead of the plain mean
//   gamma:  a question is only kept when its gain is at least gamma
// and the search for the best question with bins (a histogram) instead of trying every gap.
// Tested against XGBoost itself (tree_method "exact") in tests/ml/xgb.test.ts.

import { runGradientBoosting, type BoostedModel, type BoostingOptions } from './gradientBoosting';
import type { Point } from './linearRegression';
import type { TreeNode } from './tree';

/** XGBoost only asks a question when it gains more than this (its own tiny limit). */
const SMALLEST_GAIN = 1e-6;

const score = (sum: number, count: number, lambda: number) => (sum * sum) / (count + lambda);

/** How much a question helps: the score of the left part plus the score of the right part minus the score of both together. */
export function splitGain(sumLeft: number, countLeft: number, sumRight: number, countRight: number, lambda: number): number {
  return score(sumLeft, countLeft, lambda) + score(sumRight, countRight, lambda) - score(sumLeft + sumRight, countLeft + countRight, lambda);
}

export type XgbTreeOptions = { maxDepth: number; lambda: number; gamma: number };
const atLeastZero = (value: number) => (Number.isFinite(value) ? Math.max(0, value) : 0);

/** One tree fitted to the errors (residuals), with the penalty lambda on the leaf values and the smallest gain gamma. */
export function buildXgbTree(inputs: Point[], residuals: number[], options: XgbTreeOptions): TreeNode {
  const maxDepth = Number.isFinite(options.maxDepth) ? Math.max(0, Math.round(options.maxDepth)) : 0;
  const lambda = atLeastZero(options.lambda);
  const gamma = atLeastZero(options.gamma);
  const pick = (index: number, feature: 0 | 1) => (feature === 0 ? inputs[index].x : inputs[index].y);
  let nextId = 0;

  function grow(indexes: number[], depth: number): TreeNode {
    const count = indexes.length;
    const sum = indexes.reduce((total, index) => total + residuals[index], 0);
    const squares = indexes.reduce((total, index) => total + residuals[index] ** 2, 0);
    const leaf: TreeNode = {
      kind: 'leaf',
      id: nextId++,
      depth,
      count,
      classCounts: [],
      value: count + lambda > 0 ? sum / (count + lambda) : 0,
      impurity: count > 0 ? Math.max(0, squares / count - (sum / count) ** 2) : 0,
    };
    if (depth >= maxDepth || count < 2) return leaf;

    let best: { feature: 0 | 1; threshold: number; gain: number } | null = null;
    for (const feature of [0, 1] as const) {
      const sorted = indexes.slice().sort((a, b) => pick(a, feature) - pick(b, feature));
      let sumLeft = 0;
      for (let i = 0; i < sorted.length - 1; i++) {
        sumLeft += residuals[sorted[i]];
        const here = pick(sorted[i], feature);
        const next = pick(sorted[i + 1], feature);
        if (here === next) continue;
        const gain = splitGain(sumLeft, i + 1, sum - sumLeft, count - i - 1, lambda);
        if (!best || gain > best.gain + 1e-12) best = { feature, threshold: (here + next) / 2, gain };
      }
    }
    if (!best || best.gain <= SMALLEST_GAIN) return leaf;

    const { feature, threshold, gain } = best;
    const left = grow(indexes.filter((index) => pick(index, feature) <= threshold), depth + 1);
    const right = grow(indexes.filter((index) => pick(index, feature) > threshold), depth + 1);
    // like XGBoost, the tree is grown first and cut back afterwards, from the bottom up:
    // a question with two leaves below it is taken away again when it gained less than gamma
    if (left.kind === 'leaf' && right.kind === 'leaf' && gain < gamma) return leaf;
    return { ...leaf, kind: 'split', feature, threshold, gain, left, right };
  }

  return grow(inputs.map((_, index) => index), 0);
}

export type XgbOptions = BoostingOptions & { lambda: number; gamma: number };

/** Gradient boosting where every tree is built with lambda and gamma. With both at 0 it is plain gradient boosting. */
export function runXgb(inputs: Point[], answers: number[], options: XgbOptions): BoostedModel {
  return runGradientBoosting(inputs, answers, options, (points, residuals) => buildXgbTree(points, residuals, options));
}

export type SplitCandidate = { threshold: number; gain: number };

/**
 * The search for the best question on one input with bins: the points are sorted and cut into `bins` parts of
 * about the same size, and only the borders between the parts are tried. With as many bins as points, every gap
 * between two points is tried, which is the exact search.
 */
export function histogramSplits(xs: number[], residuals: number[], bins: number, lambda: number): { candidates: SplitCandidate[]; best: SplitCandidate | null } {
  const n = xs.length;
  const parts = Number.isFinite(bins) ? Math.min(n, Math.round(bins)) : 0;
  const candidates: SplitCandidate[] = [];
  if (parts < 2) return { candidates, best: null };

  const penalty = atLeastZero(lambda);
  const order = xs.map((_, index) => index).sort((a, b) => xs[a] - xs[b]);
  const sumUpTo = [0]; // sumUpTo[k] = the sum of the errors of the k points with the smallest inputs
  for (const index of order) sumUpTo.push(sumUpTo[sumUpTo.length - 1] + residuals[index]);

  const borders = new Set<number>();
  for (let k = 1; k < parts; k++) borders.add(Math.round((k * n) / parts));
  for (const countLeft of borders) {
    const here = xs[order[countLeft - 1]];
    const next = xs[order[countLeft]];
    if (here === next) continue; // points with the same input cannot be cut apart
    candidates.push({ threshold: (here + next) / 2, gain: splitGain(sumUpTo[countLeft], countLeft, sumUpTo[n] - sumUpTo[countLeft], n - countLeft, penalty) });
  }
  const best = candidates.reduce<SplitCandidate | null>((top, candidate) => (!top || candidate.gain > top.gain ? candidate : top), null);
  return { candidates, best };
}
