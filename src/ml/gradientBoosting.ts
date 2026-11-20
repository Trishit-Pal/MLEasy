// Gradient boosting for a number, with the squared error as the loss.
// Start from the mean. Each round fits a small tree to the errors that are left, and adds a share of it.
// Tested round by round against scikit-learn's GradientBoostingRegressor (tests/ml/gradientBoosting.test.ts).

import type { Point } from './linearRegression';
import { buildRegressionTree, predictTree, type TreeNode } from './tree';

export const MAX_BOOSTED_TREES = 100;
const SMALLEST_RATE = 0.001;

export type BoostedModel = {
  /** the prediction before the first tree: the mean of the answers */
  start: number;
  /** the share of every tree that is added (after bringing it into range) */
  learningRate: number;
  trees: TreeNode[];
};

export type BoostingOptions = { trees: number; learningRate: number; maxDepth: number };

/** How one tree is fitted to the errors. The default is a plain regression tree; the XGBoost lesson passes its own. */
export type TreeBuilder = (inputs: Point[], residuals: number[]) => TreeNode;

export function runGradientBoosting(inputs: Point[], answers: number[], options: BoostingOptions, buildTree?: TreeBuilder): BoostedModel {
  const wanted = Number.isFinite(options.trees) ? Math.min(MAX_BOOSTED_TREES, Math.max(0, Math.round(options.trees))) : 0;
  const learningRate = Number.isFinite(options.learningRate) ? Math.min(1, Math.max(SMALLEST_RATE, options.learningRate)) : SMALLEST_RATE;
  if (inputs.length === 0) return { start: 0, learningRate, trees: [] };

  const start = answers.reduce((sum, v) => sum + v, 0) / answers.length;
  const predictions = answers.map(() => start);
  const trees: TreeNode[] = [];
  for (let round = 0; round < wanted; round++) {
    // the errors that are left: for the squared error they are also the downhill direction of the loss
    const residuals = answers.map((answer, i) => answer - predictions[i]);
    const tree = buildTree ? buildTree(inputs, residuals) : buildRegressionTree(inputs, residuals, { maxDepth: options.maxDepth });
    inputs.forEach((p, i) => (predictions[i] += learningRate * predictTree(tree, p)));
    trees.push(tree);
  }
  return { start, learningRate, trees };
}

/** The prediction of the start value plus the first `upTo` trees. */
export function boostedPredict(model: BoostedModel, p: Point, upTo = model.trees.length): number {
  let prediction = model.start;
  for (let i = 0; i < Math.min(model.trees.length, upTo); i++) prediction += model.learningRate * predictTree(model.trees[i], p);
  return prediction;
}

/** The mean squared error on these points after 0, 1, 2, … trees: one more entry than there are trees. */
export function stagedLoss(model: BoostedModel, inputs: Point[], answers: number[]): number[] {
  const predictions = answers.map(() => model.start);
  const loss = () => (answers.length === 0 ? 0 : answers.reduce((sum, answer, i) => sum + (answer - predictions[i]) ** 2, 0) / answers.length);
  const losses = [loss()];
  for (const tree of model.trees) {
    inputs.forEach((p, i) => (predictions[i] += model.learningRate * predictTree(tree, p)));
    losses.push(loss());
  }
  return losses;
}
