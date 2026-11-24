// State and drawing data for the decision tree lesson, part 1: a tree that sorts points into groups (regions made of
// rectangles, the tree itself, the path of a new point). Part 2 is in numberTreeState.ts, part 3 in stairsState.ts.

import { clamp, type Domain } from '../components/plot/geometry';
import type { PlaygroundMessage } from '../components/plot/PlaygroundFrame';
import type { PlotHeatmap, PlotPoint } from '../components/plot/Plot2D';
import { classCount, regionGrid, type Labelled } from '../ml/classData';
import type { Point } from '../ml/linearRegression';
import { trainTestSplit } from '../ml/split';
import { buildClassTree, leafCount, leafOf, predictTree, type Criterion, type TreeLeaf, type TreeNode } from '../ml/tree';
import { CLASS_SHAPES, INITIAL_DATA, centreOf, classesOf, domainsOf, isNewDataAction, onGraph, pointsOf, reduceData, type DataAction, type DataState } from './classDataState';

/** A whole number inside the range; a value that is not a number keeps the old one. */
export const within = (value: number, range: Domain, fallback: number) => (Number.isFinite(value) ? Math.round(clamp(value, range)) : fallback);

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

const MOONS: DataState = { ...INITIAL_DATA, dataset: 'moons' };
export const INITIAL: State = { data: MOONS, maxDepth: 3, minLeaf: 1, criterion: 'gini', probe: centreOf(MOONS) };

export function reduce(state: State, action: Action): State {
  switch (action.type) {
    case 'reset':
      return INITIAL;
    case 'data': {
      const data = reduceData(state.data, action.action, POINT_CAP);
      const isNewData = isNewDataAction(action.action);
      return { ...state, data, probe: isNewData ? centreOf(data) : state.probe };
    }
    case 'setMaxDepth':
      return { ...state, maxDepth: within(action.maxDepth, DEPTH_RANGE, state.maxDepth) };
    case 'setMinLeaf':
      return { ...state, minLeaf: within(action.minLeaf, MIN_LEAF_RANGE, state.minLeaf) };
    case 'setCriterion':
      return { ...state, criterion: action.criterion === 'entropy' ? 'entropy' : 'gini' };
    case 'moveProbe':
      return { ...state, probe: onGraph(state.data, action.p) };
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
