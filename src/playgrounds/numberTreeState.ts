// State and drawing data for the decision tree lesson, part 2: a tree that predicts a number from one input (a step function).

import type { Domain } from '../components/plot/geometry';
import wavy from '../data/datasets/wavy.json';
import type { Point } from '../ml/linearRegression';
import { buildRegressionTree, leafCount, predictTree, type TreeNode } from '../ml/tree';
import { within } from './treeState';

export const WAVY: Point[] = wavy;
export const NUMBER_DEPTH_RANGE: Domain = [0, 6];
export const WAVY_X_DOMAIN: Domain = [0, 5];
export const WAVY_Y_DOMAIN: Domain = [-5, 45];
const WAVY_INPUTS: Point[] = WAVY.map((p) => ({ x: p.x, y: 0 }));
const WAVY_ANSWERS = WAVY.map((p) => p.y);

export type State = { maxDepth: number };
export type Action = { type: 'reset' } | { type: 'setMaxDepth'; maxDepth: number };
export const INITIAL: State = { maxDepth: 2 };

export function reduce(state: State, action: Action): State {
  if (action.type === 'reset') return INITIAL;
  return { maxDepth: within(action.maxDepth, NUMBER_DEPTH_RANGE, state.maxDepth) };
}

export const thresholdsOf = (node: TreeNode): number[] => (node.kind === 'leaf' ? [] : [...thresholdsOf(node.left), node.threshold, ...thresholdsOf(node.right)]);

export type View = {
  tree: TreeNode;
  xDomain: Domain;
  yDomain: Domain;
  /** the model as a path: flat pieces with a jump at every question */
  steps: Point[];
  leaves: number;
  /** mean squared error on the points */
  loss: number;
};

export function view(state: State): View {
  const tree = buildRegressionTree(WAVY_INPUTS, WAVY_ANSWERS, { maxDepth: state.maxDepth });
  const edges = [WAVY_X_DOMAIN[0], ...thresholdsOf(tree).sort((a, b) => a - b), WAVY_X_DOMAIN[1]];
  const steps: Point[] = [];
  for (let i = 0; i < edges.length - 1; i++) {
    const height = predictTree(tree, { x: (edges[i] + edges[i + 1]) / 2, y: 0 });
    steps.push({ x: edges[i], y: height }, { x: edges[i + 1], y: height });
  }
  return {
    tree,
    xDomain: WAVY_X_DOMAIN,
    yDomain: WAVY_Y_DOMAIN,
    steps,
    leaves: leafCount(tree),
    loss: WAVY.reduce((sum, p, i) => sum + (predictTree(tree, WAVY_INPUTS[i]) - p.y) ** 2, 0) / WAVY.length,
  };
}
