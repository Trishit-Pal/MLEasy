// State and drawing data for the decision tree lesson, part 3: a tree that predicts a number from two inputs (boxes on the floor,
// each with one height), for the 3D graph.

import { linspace, wholeOr, type Domain } from '../components/plot/geometry';
import ageSalary from '../data/datasets/age-salary.json';
import type { Point } from '../ml/linearRegression';
import { buildRegressionTree, leafCount, predictTree, type TreeNode } from '../ml/tree';

/** 40 people: their age, their salary in thousands, and the money they spend on travel in a month. */
export const PEOPLE = ageSalary.map((row) => ({ x: row.age, y: row.salary / 1000, z: row.spend }));
export const PEOPLE_INPUTS: Point[] = PEOPLE.map((p) => ({ x: p.x, y: p.y }));
export const PEOPLE_ANSWERS = PEOPLE.map((p) => p.z);
export const AGE_DOMAIN: Domain = [20, 60];
export const SALARY_DOMAIN: Domain = [15, 95];
export const STAIRS_GRID = 61;
/** Stand at a corner that shows the steps going up towards older people with higher salaries. */
export const STAIRS_VIEW = { x: -1.6, y: -1.6, z: 0.9 };
export const STAIRS_DEPTH_RANGE: Domain = [0, 5];

export type State = { maxDepth: number };
export type Action = { type: 'reset' } | { type: 'setMaxDepth'; maxDepth: number };
export const INITIAL: State = { maxDepth: 2 };

export function reduce(state: State, action: Action): State {
  if (action.type === 'reset') return INITIAL;
  return { maxDepth: wholeOr(action.maxDepth, STAIRS_DEPTH_RANGE, state.maxDepth) };
}

export type View = {
  tree: TreeNode;
  /** the answer of the tree over the whole floor: flat boxes, one height for every leaf */
  surface: { x: number[]; y: number[]; z: number[][]; points: { x: number; y: number; z: number }[] };
  leaves: number;
  loss: number;
};

export function view(state: State): View {
  const tree = buildRegressionTree(PEOPLE_INPUTS, PEOPLE_ANSWERS, { maxDepth: state.maxDepth });
  const x = linspace(...AGE_DOMAIN, STAIRS_GRID);
  const y = linspace(...SALARY_DOMAIN, STAIRS_GRID);
  return {
    tree,
    surface: { x, y, z: y.map((yy) => x.map((xx) => predictTree(tree, { x: xx, y: yy }))), points: PEOPLE },
    leaves: leafCount(tree),
    loss: PEOPLE.reduce((sum, p, i) => sum + (predictTree(tree, PEOPLE_INPUTS[i]) - p.z) ** 2, 0) / PEOPLE.length,
  };
}
