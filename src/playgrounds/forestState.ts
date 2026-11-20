// State and drawing data for the "bagging and random forest" lesson:
// the regions of the whole forest, small pictures of single trees, the votes for a new point, and the out-of-bag score.

import { clamp, type Domain } from '../components/plot/geometry';
import type { PlaygroundMessage } from '../components/plot/PlaygroundFrame';
import type { PlotHeatmap, PlotPoint } from '../components/plot/Plot2D';
import { classCount, regionGrid } from '../ml/classData';
import { MAX_TREES, buildForest, forestVotes, outOfBagCurve, predictForest, type Forest } from '../ml/forest';
import type { Point } from '../ml/linearRegression';
import { predictTree } from '../ml/tree';
import { INITIAL_DATA, classesOf, domainsOf, pointsOf, reduceData, type DataAction, type DataState } from './classDataState';

const CLASS_SHAPES = ['circle', 'square', 'triangle', 'diamond'] as const;
export const TREES_RANGE: Domain = [1, MAX_TREES];
export const DEPTH_RANGE: Domain = [1, 8];
/** The axis for the out-of-bag score. It starts at 0: a few small trees on hard data are right for less than half of the points. */
export const OOB_AXIS: Domain = [0, 1.04];
export const POINT_CAP = 200;
/** How many single trees are shown as small pictures. */
export const THUMB_COUNT = 6;
const THUMB_CELLS = 32;

export type State = {
  data: DataState;
  /** how many of the trees vote */
  trees: number;
  maxDepth: number;
  /** inputs that a tree may look at for each question: 1 = random forest, 2 = plain bagging */
  featuresPerSplit: 1 | 2;
  seed: number;
  /** a new point that the forest is asked about */
  probe: Point;
};

export type Action =
  | { type: 'reset' }
  | { type: 'data'; action: DataAction }
  | { type: 'setTrees'; trees: number }
  | { type: 'setMaxDepth'; maxDepth: number }
  | { type: 'setFeatures'; featuresPerSplit: 1 | 2 }
  | { type: 'newTrees' }
  | { type: 'moveProbe'; p: Point };

const centreOf = (data: DataState): Point => {
  const { xDomain, yDomain } = domainsOf(data);
  return { x: (xDomain[0] + xDomain[1]) / 2, y: (yDomain[0] + yDomain[1]) / 2 };
};
const whole = (value: number, range: Domain, fallback: number) => (Number.isFinite(value) ? Math.round(clamp(value, range)) : fallback);

const MOONS: DataState = { ...INITIAL_DATA, dataset: 'moons' };
export const INITIAL: State = { data: MOONS, trees: 25, maxDepth: 8, featuresPerSplit: 1, seed: 1, probe: centreOf(MOONS) };

export function reduce(state: State, action: Action): State {
  switch (action.type) {
    case 'reset':
      return INITIAL;
    case 'data': {
      const data = reduceData(state.data, action.action, POINT_CAP);
      const isNewData = action.action.type === 'setDataset' || action.action.type === 'setCsv' || action.action.type === 'clearCsv';
      return { ...state, data, probe: isNewData ? centreOf(data) : state.probe };
    }
    case 'setTrees':
      return { ...state, trees: whole(action.trees, TREES_RANGE, state.trees) };
    case 'setMaxDepth':
      return { ...state, maxDepth: whole(action.maxDepth, DEPTH_RANGE, state.maxDepth) };
    case 'setFeatures':
      return { ...state, featuresPerSplit: action.featuresPerSplit === 2 ? 2 : 1 };
    case 'newTrees':
      return { ...state, seed: state.seed + 1 };
    case 'moveProbe': {
      const { xDomain, yDomain } = domainsOf(state.data);
      return { ...state, probe: { x: clamp(action.p.x, xDomain), y: clamp(action.p.y, yDomain) } };
    }
  }
}

/**
 * The whole forest of 100 trees. It depends on the data, the depth, the inputs per question and the seed,
 * but not on how many trees vote: the slider only switches trees on and off, it never grows new ones.
 */
export function computeForest(state: State): Forest {
  return buildForest(pointsOf(state.data), classesOf(state.data), {
    trees: MAX_TREES,
    maxDepth: state.maxDepth,
    featuresPerSplit: state.featuresPerSplit,
    seed: state.seed,
  });
}

export type Model = {
  regions: PlotHeatmap | null;
  /** the answers of the first few single trees over the whole graph, as small grids */
  thumbs: number[][][];
  /** the out-of-bag score for every number of trees that can be judged: x = number of trees, y = score */
  oobCurve: Point[];
};

/** Everything that depends on the forest and the number of trees that vote, but not on the place of the new point. */
export function computeModel(state: State, forest: Forest): Model {
  const points = pointsOf(state.data);
  const { xDomain, yDomain } = domainsOf(state.data);
  if (classCount(points) < 2) return { regions: null, thumbs: [], oobCurve: [] };

  return {
    regions: { kind: 'classes', values: regionGrid((p) => predictForest(forest, p, state.trees), xDomain, yDomain) },
    thumbs: forest.trees.slice(0, Math.min(THUMB_COUNT, state.trees)).map((tree) => regionGrid((p) => predictTree(tree, p), xDomain, yDomain, THUMB_CELLS)),
    oobCurve: outOfBagCurve(forest, points).flatMap((score, index) => (score === null ? [] : [{ x: index + 1, y: score }])),
  };
}

export type View = Model & {
  /** the data points, and last the new point */
  points: PlotPoint[];
  dataCount: number;
  xDomain: Domain;
  yDomain: Domain;
  /** how many of the trees that are switched on vote for each group */
  votes: number[] | null;
  probeLabel: number | null;
  trainAccuracy: number | null;
  /** the out-of-bag score for the trees that are switched on; null when no point can be judged yet */
  oob: number | null;
  message: PlaygroundMessage | null;
};

export function view(state: State, forest: Forest = computeForest(state), model: Model = computeModel(state, forest)): View {
  const data = pointsOf(state.data);
  const { xDomain, yDomain } = domainsOf(state.data);
  const points: PlotPoint[] = [
    ...data.map((p) => ({ x: p.x, y: p.y, series: p.label, shape: CLASS_SHAPES[p.label] })),
    { ...state.probe, series: 5, shape: 'cross' as const },
  ];
  const common = { ...model, points, dataCount: data.length, xDomain, yDomain };

  if (classCount(data) < 2) {
    return { ...common, votes: null, probeLabel: null, trainAccuracy: null, oob: null, message: { tone: 'info', text: 'The model needs examples of at least two groups.' } };
  }
  return {
    ...common,
    votes: forestVotes(forest, state.probe, state.trees),
    probeLabel: predictForest(forest, state.probe, state.trees),
    trainAccuracy: data.filter((p) => predictForest(forest, p, state.trees) === p.label).length / data.length,
    oob: model.oobCurve.find((p) => p.x === state.trees)?.y ?? null,
    message: null,
  };
}
