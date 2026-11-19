// State and drawing data for the k-nearest neighbours lesson:
// coloured regions, a new point with its k neighbours and their votes, and how good each k is.

import { clamp, type Domain } from '../components/plot/geometry';
import type { PlaygroundMessage } from '../components/plot/PlaygroundFrame';
import type { PlotHeatmap, PlotPoint } from '../components/plot/Plot2D';
import { classCount, regionGrid, type Labelled } from '../ml/classData';
import { knnPredict, type Metric } from '../ml/knn';
import type { Point } from '../ml/linearRegression';
import { trainTestSplit } from '../ml/split';
import { INITIAL_DATA, domainsOf, pointsOf, reduceData, type DataAction, type DataState } from './classDataState';

const CLASS_SHAPES = ['circle', 'square', 'triangle', 'diamond'] as const;
export const K_RANGE: Domain = [1, 25];
export const POINT_CAP = 200;
/** The share of the points that is kept aside to see how well each k does on points it has not seen. */
const UNSEEN_SHARE = 0.3;
const SPLIT_SEED = 1;
const MIN_POINTS_FOR_CURVES = 10;

export type State = {
  data: DataState;
  k: number;
  metric: Metric;
  /** true: a closer neighbour counts more (its vote is 1 ÷ distance) */
  weighted: boolean;
  /** a new point that the model is asked about */
  probe: Point;
};

export type Action =
  | { type: 'reset' }
  | { type: 'data'; action: DataAction }
  | { type: 'setK'; k: number }
  | { type: 'setMetric'; metric: Metric }
  | { type: 'setWeighted'; weighted: boolean }
  | { type: 'moveProbe'; p: Point };

const centreOf = (data: DataState): Point => {
  const { xDomain, yDomain } = domainsOf(data);
  return { x: (xDomain[0] + xDomain[1]) / 2, y: (yDomain[0] + yDomain[1]) / 2 };
};

const MOONS: DataState = { ...INITIAL_DATA, dataset: 'moons' };
export const INITIAL: State = { data: MOONS, k: 5, metric: 'euclidean', weighted: false, probe: centreOf(MOONS) };

export function reduce(state: State, action: Action): State {
  switch (action.type) {
    case 'reset':
      return INITIAL;
    case 'data': {
      const data = reduceData(state.data, action.action, POINT_CAP);
      const isNewData = action.action.type === 'setDataset' || action.action.type === 'setCsv' || action.action.type === 'clearCsv';
      return { ...state, data, probe: isNewData ? centreOf(data) : state.probe };
    }
    case 'setK':
      return { ...state, k: Number.isFinite(action.k) ? Math.round(clamp(action.k, K_RANGE)) : state.k };
    case 'setMetric':
      return { ...state, metric: action.metric === 'manhattan' ? 'manhattan' : 'euclidean' };
    case 'setWeighted':
      return { ...state, weighted: Boolean(action.weighted) };
    case 'moveProbe': {
      const { xDomain, yDomain } = domainsOf(state.data);
      return { ...state, probe: { x: clamp(action.p.x, xDomain), y: clamp(action.p.y, yDomain) } };
    }
  }
}

const share = (right: number, all: number) => (all === 0 ? 0 : right / all);
const accuracyOn = (known: Labelled[], asked: Labelled[], k: number, metric: Metric, weighted: boolean) =>
  share(asked.filter((p) => knnPredict(known, p, k, metric, weighted)!.label === p.label).length, asked.length);

export type Model = {
  /** the group for every small cell of the graph; null when there are not two groups */
  regions: PlotHeatmap | null;
  /** for every k from 1 to 25: the share of right answers on points the model has seen, and on points kept aside */
  curves: { seen: Point[]; unseen: Point[] } | null;
};

/**
 * Everything that is slow to work out. It depends on the data, k, the distance and the weighting,
 * but not on the place of the new point, so dragging that point stays smooth.
 */
export function computeModel(state: State): Model {
  const points = pointsOf(state.data);
  const { xDomain, yDomain } = domainsOf(state.data);
  if (classCount(points) < 2) return { regions: null, curves: null };

  const regions: PlotHeatmap = {
    kind: 'classes',
    values: regionGrid((p) => knnPredict(points, p, state.k, state.metric, state.weighted)!.label, xDomain, yDomain),
  };
  if (points.length < MIN_POINTS_FOR_CURVES) return { regions, curves: null };

  const { train, test } = trainTestSplit(points, UNSEEN_SHARE, SPLIT_SEED);
  const ks = Array.from({ length: K_RANGE[1] - K_RANGE[0] + 1 }, (_, i) => K_RANGE[0] + i);
  return {
    regions,
    curves: {
      seen: ks.map((k) => ({ x: k, y: accuracyOn(train, train, k, state.metric, state.weighted) })),
      unseen: ks.map((k) => ({ x: k, y: accuracyOn(train, test, k, state.metric, state.weighted) })),
    },
  };
}

export type View = Model & {
  /** the data points, and last the new point */
  points: PlotPoint[];
  dataCount: number;
  xDomain: Domain;
  yDomain: Domain;
  /** the k that is really used: never more than the number of points */
  usedK: number;
  /** the places of the neighbours that vote for the new point, the closest first */
  neighbours: Point[];
  votes: number[] | null;
  probeLabel: number | null;
  /** the share of the data points that get their own group back */
  trainAccuracy: number | null;
  message: PlaygroundMessage | null;
};

export function view(state: State, model: Model = computeModel(state)): View {
  const data = pointsOf(state.data);
  const { xDomain, yDomain } = domainsOf(state.data);
  const points: PlotPoint[] = [
    ...data.map((p) => ({ x: p.x, y: p.y, series: p.label, shape: CLASS_SHAPES[p.label] })),
    { ...state.probe, series: 5, shape: 'cross' as const },
  ];
  const usedK = Math.min(state.k, Math.max(1, data.length));
  const common = { ...model, points, dataCount: data.length, xDomain, yDomain, usedK };

  if (classCount(data) < 2) {
    return { ...common, neighbours: [], votes: null, probeLabel: null, trainAccuracy: null, message: { tone: 'info', text: 'The model needs examples of at least two groups.' } };
  }

  const answer = knnPredict(data, state.probe, state.k, state.metric, state.weighted)!;
  return {
    ...common,
    neighbours: answer.neighbours.map((index) => ({ x: data[index].x, y: data[index].y })),
    votes: answer.votes,
    probeLabel: answer.label,
    trainAccuracy: accuracyOn(data, data, state.k, state.metric, state.weighted),
    message: usedK < state.k ? { tone: 'info', text: `There are only ${data.length} points, so k = ${usedK} is used.` } : null,
  };
}
