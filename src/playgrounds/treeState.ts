// State and drawing data for the decision tree lesson.
// Part 1: a tree that sorts points into groups (regions made of rectangles, the tree itself, the path of a new point).
// Part 2: a tree that predicts a number from one input (a step function).
// Part 3: a tree that predicts a number from two inputs (boxes on the floor, each with one height), for the 3D graph.

import { clamp, type Domain } from '../components/plot/geometry';
import type { PlaygroundMessage } from '../components/plot/PlaygroundFrame';
import type { PlotHeatmap, PlotPoint } from '../components/plot/Plot2D';
import ageSalary from '../data/datasets/age-salary.json';
import wavy from '../data/datasets/wavy.json';
import { classCount, regionGrid, type Labelled } from '../ml/classData';
import type { Point } from '../ml/linearRegression';
import { trainTestSplit } from '../ml/split';
import { buildClassTree, buildRegressionTree, leafCount, leafOf, predictTree, type Criterion, type TreeLeaf, type TreeNode } from '../ml/tree';
import { INITIAL_DATA, classesOf, domainsOf, pointsOf, reduceData, type DataAction, type DataState } from './classDataState';

const CLASS_SHAPES = ['circle', 'square', 'triangle', 'diamond'] as const;
const within = (value: number, range: Domain, fallback: number) => (Number.isFinite(value) ? Math.round(clamp(value, range)) : fallback);

// ---------- Part 1: sorting into groups ----------

export const DEPTH_RANGE: Domain = [0, 8];
/** The axis for a share of right answers. It starts at 0: with three or four groups a tree without a question is right for well under a third. */
export const ACCURACY_AXIS: Domain = [0, 1.04];
export const MIN_LEAF_RANGE: Domain = [1, 40];
export const POINT_CAP = 200;
const UNSEEN_SHARE = 0.3;
const SPLIT_SEED = 1;
const MIN_POINTS_FOR_CURVES = 10;

export type State = {
  data: DataState;
  /** the longest chain of questions that the tree may ask */
  maxDepth: number;
  /** no question may leave fewer points than this on one side */
  minLeaf: number;
  criterion: Criterion;
  /** a new point that is sent down the tree */
  probe: Point;
};

export type Action =
  | { type: 'reset' }
  | { type: 'data'; action: DataAction }
  | { type: 'setMaxDepth'; maxDepth: number }
  | { type: 'setMinLeaf'; minLeaf: number }
  | { type: 'setCriterion'; criterion: Criterion }
  | { type: 'moveProbe'; p: Point };

const centreOf = (data: DataState): Point => {
  const { xDomain, yDomain } = domainsOf(data);
  return { x: (xDomain[0] + xDomain[1]) / 2, y: (yDomain[0] + yDomain[1]) / 2 };
};

const MOONS: DataState = { ...INITIAL_DATA, dataset: 'moons' };
export const INITIAL: State = { data: MOONS, maxDepth: 3, minLeaf: 1, criterion: 'gini', probe: centreOf(MOONS) };

export function reduce(state: State, action: Action): State {
  switch (action.type) {
    case 'reset':
      return INITIAL;
    case 'data': {
      const data = reduceData(state.data, action.action, POINT_CAP);
      const isNewData = action.action.type === 'setDataset' || action.action.type === 'setCsv' || action.action.type === 'clearCsv';
      return { ...state, data, probe: isNewData ? centreOf(data) : state.probe };
    }
    case 'setMaxDepth':
      return { ...state, maxDepth: within(action.maxDepth, DEPTH_RANGE, state.maxDepth) };
    case 'setMinLeaf':
      return { ...state, minLeaf: within(action.minLeaf, MIN_LEAF_RANGE, state.minLeaf) };
    case 'setCriterion':
      return { ...state, criterion: action.criterion === 'entropy' ? 'entropy' : 'gini' };
    case 'moveProbe': {
      const { xDomain, yDomain } = domainsOf(state.data);
      return { ...state, probe: { x: clamp(action.p.x, xDomain), y: clamp(action.p.y, yDomain) } };
    }
  }
}

const accuracyOf = (tree: TreeNode, points: Labelled[]) => (points.length === 0 ? 0 : points.filter((p) => predictTree(tree, p) === p.label).length / points.length);

export type Model = {
  tree: TreeNode;
  regions: PlotHeatmap | null;
  /** for every depth from 0 to 8: the share of right answers on points the tree was built from, and on points kept aside */
  curves: { seen: Point[]; unseen: Point[] } | null;
};

/** Everything that depends on the data and the settings, but not on the place of the new point. */
export function computeModel(state: State): Model {
  const points = pointsOf(state.data);
  const { xDomain, yDomain } = domainsOf(state.data);
  const classes = classesOf(state.data);
  const options = { minSamplesLeaf: state.minLeaf, criterion: state.criterion };
  const tree = buildClassTree(points, classes, { ...options, maxDepth: state.maxDepth });
  const regions: PlotHeatmap | null = points.length === 0 ? null : { kind: 'classes', values: regionGrid((p) => predictTree(tree, p), xDomain, yDomain) };
  if (classCount(points) < 2 || points.length < MIN_POINTS_FOR_CURVES) return { tree, regions, curves: null };

  const { train, test } = trainTestSplit(points, UNSEEN_SHARE, SPLIT_SEED);
  const depths = Array.from({ length: DEPTH_RANGE[1] - DEPTH_RANGE[0] + 1 }, (_, i) => DEPTH_RANGE[0] + i);
  const trees = depths.map((maxDepth) => buildClassTree(train, classes, { ...options, maxDepth }));
  return {
    tree,
    regions,
    curves: {
      seen: depths.map((depth, i) => ({ x: depth, y: accuracyOf(trees[i], train) })),
      unseen: depths.map((depth, i) => ({ x: depth, y: accuracyOf(trees[i], test) })),
    },
  };
}

export type SplitLine = { id: number; from: Point; to: Point };
/** One answered question on the way of the new point down the tree. */
export type PathStep = { feature: 0 | 1; value: number; threshold: number; isYes: boolean };

/** The line of every question, cut to the box of the graph that the question is asked in. The root comes first. */
function splitLinesOf(node: TreeNode, xDomain: Domain, yDomain: Domain): SplitLine[] {
  if (node.kind === 'leaf') return [];
  const { threshold: t } = node;
  if (node.feature === 0) {
    return [
      { id: node.id, from: { x: t, y: yDomain[0] }, to: { x: t, y: yDomain[1] } },
      ...splitLinesOf(node.left, [xDomain[0], t], yDomain),
      ...splitLinesOf(node.right, [t, xDomain[1]], yDomain),
    ];
  }
  return [
    { id: node.id, from: { x: xDomain[0], y: t }, to: { x: xDomain[1], y: t } },
    ...splitLinesOf(node.left, xDomain, [yDomain[0], t]),
    ...splitLinesOf(node.right, xDomain, [t, yDomain[1]]),
  ];
}

export type View = Model & {
  /** the data points, and last the new point */
  points: PlotPoint[];
  dataCount: number;
  xDomain: Domain;
  yDomain: Domain;
  splitLines: SplitLine[];
  questions: number;
  leaves: number;
  /** the ids of the nodes that the new point passes, from the root to its leaf */
  path: number[];
  pathText: PathStep[];
  probeLeaf: TreeLeaf;
  probeLabel: number;
  trainAccuracy: number | null;
  message: PlaygroundMessage | null;
};

export function view(state: State, model: Model = computeModel(state)): View {
  const data = pointsOf(state.data);
  const { xDomain, yDomain } = domainsOf(state.data);
  const { tree } = model;
  const points: PlotPoint[] = [
    ...data.map((p) => ({ x: p.x, y: p.y, series: p.label, shape: CLASS_SHAPES[p.label] })),
    { ...state.probe, series: 5, shape: 'cross' as const },
  ];

  const path: number[] = [];
  const pathText: PathStep[] = [];
  let node = tree;
  while (node.kind === 'split') {
    path.push(node.id);
    const value = node.feature === 0 ? state.probe.x : state.probe.y;
    const isYes = value <= node.threshold;
    pathText.push({ feature: node.feature, value, threshold: node.threshold, isYes });
    node = isYes ? node.left : node.right;
  }
  path.push(node.id);

  let message: PlaygroundMessage | null = null;
  if (classCount(data) < 2) message = { tone: 'info', text: 'The model needs examples of at least two groups.' };
  else if (tree.kind === 'leaf') {
    const biggest = Math.max(...tree.classCounts);
    const isTie = tree.classCounts.filter((count) => count === biggest).length > 1;
    message = {
      tone: 'info',
      text: isTie
        ? 'The tree has no question. It gives the same answer for every point. The biggest groups are equally big, so it answers with the first of them.'
        : 'The tree has no question. It gives the same answer, the biggest group, for every point.',
    };
  }

  const leaves = leafCount(tree);
  const probeLeaf = leafOf(tree, state.probe);
  return {
    ...model,
    points,
    dataCount: data.length,
    xDomain,
    yDomain,
    splitLines: splitLinesOf(tree, xDomain, yDomain),
    questions: leaves - 1,
    leaves,
    path,
    pathText,
    probeLeaf,
    probeLabel: probeLeaf.value,
    trainAccuracy: data.length === 0 ? null : accuracyOf(tree, data),
    message,
  };
}

// ---------- Part 2: predicting a number from one input ----------

export const WAVY: Point[] = wavy;
export const NUMBER_DEPTH_RANGE: Domain = [0, 6];
export const WAVY_X_DOMAIN: Domain = [0, 5];
export const WAVY_Y_DOMAIN: Domain = [-5, 45];
const WAVY_INPUTS: Point[] = WAVY.map((p) => ({ x: p.x, y: 0 }));
const WAVY_ANSWERS = WAVY.map((p) => p.y);

export type NumberState = { maxDepth: number };
export type NumberAction = { type: 'reset' } | { type: 'setMaxDepth'; maxDepth: number };
export const NUMBER_INITIAL: NumberState = { maxDepth: 2 };

export function reduceNumber(state: NumberState, action: NumberAction): NumberState {
  if (action.type === 'reset') return NUMBER_INITIAL;
  return { maxDepth: within(action.maxDepth, NUMBER_DEPTH_RANGE, state.maxDepth) };
}

export const thresholdsOf = (node: TreeNode): number[] => (node.kind === 'leaf' ? [] : [...thresholdsOf(node.left), node.threshold, ...thresholdsOf(node.right)]);

export type NumberView = {
  tree: TreeNode;
  xDomain: Domain;
  yDomain: Domain;
  /** the model as a path: flat pieces with a jump at every question */
  steps: Point[];
  leaves: number;
  /** mean squared error on the points */
  loss: number;
};

export function numberView(state: NumberState): NumberView {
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

// ---------- Part 3: predicting a number from two inputs ----------

/** 40 people: their age, their salary in thousands, and the money they spend on travel in a month. */
export const PEOPLE = ageSalary.map((row) => ({ x: row.age, y: row.salary / 1000, z: row.spend }));
export const PEOPLE_INPUTS: Point[] = PEOPLE.map((p) => ({ x: p.x, y: p.y }));
export const PEOPLE_ANSWERS = PEOPLE.map((p) => p.z);
export const AGE_DOMAIN: Domain = [20, 60];
export const SALARY_DOMAIN: Domain = [15, 95];
export const STAIRS_GRID = 61;
export const STAIRS_DEPTH_RANGE: Domain = [0, 5];

export type StairsState = { maxDepth: number };
export type StairsAction = { type: 'reset' } | { type: 'setMaxDepth'; maxDepth: number };
export const STAIRS_INITIAL: StairsState = { maxDepth: 2 };

export function reduceStairs(state: StairsState, action: StairsAction): StairsState {
  if (action.type === 'reset') return STAIRS_INITIAL;
  return { maxDepth: within(action.maxDepth, STAIRS_DEPTH_RANGE, state.maxDepth) };
}

export type StairsView = {
  tree: TreeNode;
  /** the answer of the tree over the whole floor: flat boxes, one height for every leaf */
  surface: { x: number[]; y: number[]; z: number[][]; points: { x: number; y: number; z: number }[] };
  leaves: number;
  loss: number;
};

export function stairsView(state: StairsState): StairsView {
  const tree = buildRegressionTree(PEOPLE_INPUTS, PEOPLE_ANSWERS, { maxDepth: state.maxDepth });
  const along = ([low, high]: Domain) => Array.from({ length: STAIRS_GRID }, (_, i) => low + ((high - low) * i) / (STAIRS_GRID - 1));
  const x = along(AGE_DOMAIN);
  const y = along(SALARY_DOMAIN);
  return {
    tree,
    surface: { x, y, z: y.map((yy) => x.map((xx) => predictTree(tree, { x: xx, y: yy }))), points: PEOPLE },
    leaves: leafCount(tree),
    loss: PEOPLE.reduce((sum, p, i) => sum + (predictTree(tree, PEOPLE_INPUTS[i]) - p.z) ** 2, 0) / PEOPLE.length,
  };
}
