// State and drawing data for the anomaly detection lesson: a score for every point and every place,
// the points with the highest scores flagged, and (for the isolation forest) the random cuts around a movable place.

import { clamp, type Domain } from '../components/plot/geometry';
import type { PlaygroundMessage } from '../components/plot/PlaygroundFrame';
import type { PlotHeatmap, PlotPath, PlotPoint } from '../components/plot/Plot2D';
import { averagePathLength, buildIsolationForest, distancesInSpreads, isolationPath, isolationScore, pathLength, pointsLeftInBox, type IsolationForest } from '../ml/anomaly';
import { CLUSTER_DATASETS } from '../ml/clusterData';
import type { Point } from '../ml/linearRegression';
import { INITIAL_CLUSTER_DATA, clusterDomainsOf, clusterPointsOf, reduceClusterData, type ClusterDataAction, type ClusterDataState } from './clusterDataState';

export const SHARE_RANGE: Domain = [0, 0.3];
export const POINT_CAP = 200;
export const TREES = 100;
export const HEAT_CELLS = 60;
const SAMPLE_SIZE = 64;
const MIN_POINTS = 3;

export type Method = 'spreads' | 'isolation';

export type State = {
  data: ClusterDataState;
  method: Method;
  /** the share of the points that is flagged as strange */
  share: number;
  /** for the random trees of the isolation forest */
  seed: number;
  /** a movable place whose score is shown */
  probe: Point;
  /** which tree's cuts are drawn around the probe */
  treeIndex: number;
};

export type Action =
  | { type: 'reset' }
  | { type: 'data'; action: ClusterDataAction }
  | { type: 'setMethod'; method: Method }
  | { type: 'setShare'; share: number }
  | { type: 'moveProbe'; p: Point }
  | { type: 'newTrees' }
  | { type: 'nextTree' };

export const INITIAL: State = { data: { ...INITIAL_CLUSTER_DATA, dataset: 'withOutliers' }, method: 'spreads', share: 0.1, seed: 1, probe: { x: 5, y: 5 }, treeIndex: 0 };

export function reduce(state: State, action: Action): State {
  switch (action.type) {
    case 'reset':
      return INITIAL;
    case 'data':
      return { ...state, data: reduceClusterData(state.data, action.action, POINT_CAP) };
    case 'setMethod':
      return { ...state, method: action.method === 'isolation' ? 'isolation' : action.method === 'spreads' ? 'spreads' : state.method };
    case 'setShare':
      return { ...state, share: Number.isFinite(action.share) ? clamp(action.share, SHARE_RANGE) : state.share };
    case 'moveProbe': {
      if (!Number.isFinite(action.p.x) || !Number.isFinite(action.p.y)) return state;
      const { xDomain, yDomain } = clusterDomainsOf(state.data);
      return { ...state, probe: { x: clamp(action.p.x, xDomain), y: clamp(action.p.y, yDomain) } };
    }
    case 'newTrees':
      return { ...state, seed: state.seed + 1, treeIndex: 0 };
    case 'nextTree':
      return { ...state, treeIndex: (state.treeIndex + 1) % TREES };
  }
}

export type Model = { scores: number[]; scoreAt(p: Point): number; forest: IsolationForest | null };

/** The score of every point for the current data and method. It does not depend on the probe or on the flagged share. */
export function computeModel(state: State): Model {
  const points = clusterPointsOf(state.data);
  if (state.method === 'spreads') return { ...distancesInSpreads(points), forest: null };
  const forest = buildIsolationForest(points, { trees: TREES, sampleSize: SAMPLE_SIZE, seed: state.seed });
  const scoreAt = (p: Point) => isolationScore(forest, p);
  return { scores: points.map(scoreAt), scoreAt, forest };
}

export type View = {
  /** the data points (flagged ones carry a ring and another colour and shape), then the probe */
  points: PlotPoint[];
  dataCount: number;
  probeIndex: number;
  xDomain: Domain;
  yDomain: Domain;
  /** the score at every place of the graph */
  heat: PlotHeatmap;
  flaggedCount: number;
  /** the lowest score among the flagged points; null when nothing is flagged */
  threshold: number | null;
  probeScore: number;
  /** for the built-in data with planted strange points: how many of them are among the flagged points */
  planted: { planted: number; found: number } | null;
  /** isolation forest only: the cuts of one tree around the probe */
  cuts: {
    lines: PlotPath[];
    /** which tree (counted from 1) */
    tree: number;
    inThisTree: number;
    /** how many points are still in the last box around the diamond (more than 1 = the tree stopped at its limit) */
    leftInBox: number;
    /** what this tree counts for in the average: its cuts, plus the usual rest when several points are left */
    countsAs: number;
    /** the mean number of cuts over all the trees, and the usual number for a point in the middle of the data */
    average: number;
    usual: number;
  } | null;
  message: PlaygroundMessage | null;
};

export function view(state: State, model: Model = computeModel(state)): View {
  const data = clusterPointsOf(state.data);
  const { xDomain, yDomain } = clusterDomainsOf(state.data);
  const n = data.length;
  const message = messageFor(state, data, model);

  // while the page says that the method cannot judge, no point is flagged
  const flaggedCount = message ? 0 : Math.min(n, Math.round(state.share * n));
  const order = model.scores.map((score, i) => [score, i]).sort((a, b) => b[0] - a[0] || a[1] - b[1]);
  const flagged = new Set(order.slice(0, flaggedCount).map(([, i]) => i));

  return {
    points: [
      ...data.map((p, i): PlotPoint => (flagged.has(i) ? { x: p.x, y: p.y, series: 1, shape: 'square', ring: true } : { x: p.x, y: p.y, series: 0, shape: 'circle' })),
      { x: state.probe.x, y: state.probe.y, shape: 'diamond' },
    ],
    dataCount: n,
    probeIndex: n,
    xDomain,
    yDomain,
    heat: heatOf(model, xDomain, yDomain),
    flaggedCount,
    threshold: flaggedCount > 0 ? order[flaggedCount - 1][0] : null,
    probeScore: model.scoreAt(state.probe),
    planted: plantedOf(state, flagged),
    cuts: model.forest && model.forest.trees.length > 0 ? cutsOf(model.forest, state, xDomain, yDomain) : null,
    message,
  };
}

/** Why the method cannot judge these points, or null when it can. */
function messageFor(state: State, data: Point[], model: Model): PlaygroundMessage | null {
  const allAtOnePlace = data.every((p) => p.x === data[0].x && p.y === data[0].y);
  const hasSpread = !allAtOnePlace && (state.method === 'isolation' || model.scores.some((score) => score > 0));
  if (data.length < MIN_POINTS) return { tone: 'info', text: `The method needs at least ${MIN_POINTS} points.` };
  if (!hasSpread) return { tone: 'info', text: 'The points have no spread in some direction (they all lie at one place or on one line), so no point can be called strange.' };
  return null;
}

/** The score in the middle of every cell of the graph. */
function heatOf(model: Model, xDomain: Domain, yDomain: Domain): PlotHeatmap {
  const middle = (index: number, [low, high]: Domain) => low + ((high - low) * (index + 0.5)) / HEAT_CELLS;
  return {
    values: Array.from({ length: HEAT_CELLS }, (_, row) => Array.from({ length: HEAT_CELLS }, (__, column) => model.scoreAt({ x: middle(column, xDomain), y: middle(row, yDomain) }))),
  };
}

/** For the built-in data with planted strange points: how many of them are among the flagged points. */
function plantedOf(state: State, flagged: Set<number>): View['planted'] {
  if (state.data.csv || state.data.dataset !== 'withOutliers') return null;
  const indexes = CLUSTER_DATASETS.withOutliers.truth.map((t, i) => (t === -1 ? i : -1)).filter((i) => i >= 0);
  return { planted: indexes.length, found: indexes.filter((i) => flagged.has(i)).length };
}

/** The cuts of one tree around the probe. Every cut is drawn only inside the box that the earlier cuts have left. */
function cutsOf(forest: IsolationForest, state: State, xDomain: Domain, yDomain: Domain): View['cuts'] {
  const treeIndex = state.treeIndex % forest.trees.length;
  const tree = forest.trees[treeIndex];
  const box = { x: [xDomain[0], xDomain[1]] as Domain, y: [yDomain[0], yDomain[1]] as Domain };
  const lines: PlotPath[] = [];
  isolationPath(tree, state.probe).forEach((cut, i) => {
    const value = clamp(cut.value, cut.feature === 0 ? box.x : box.y);
    lines.push({
      id: `cut-${i}`,
      points: cut.feature === 0 ? [{ x: value, y: box.y[0] }, { x: value, y: box.y[1] }] : [{ x: box.x[0], y: value }, { x: box.x[1], y: value }],
      series: 5,
      thin: i > 0,
      label: i === 0 ? 'The random cuts of one tree around the diamond' : '',
    });
    const side = cut.feature === 0 ? box.x : box.y;
    if (cut.goesLow) side[1] = value;
    else side[0] = value;
  });
  return {
    lines,
    tree: treeIndex + 1,
    inThisTree: lines.length,
    leftInBox: pointsLeftInBox(tree, state.probe),
    countsAs: pathLength(tree, state.probe),
    average: forest.trees.reduce((sum, each) => sum + pathLength(each, state.probe), 0) / forest.trees.length,
    usual: averagePathLength(forest.sampleSize),
  };
}
