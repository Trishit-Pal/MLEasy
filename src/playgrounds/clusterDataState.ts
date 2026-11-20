// The data part of every unsupervised playground: a built-in dataset or an uploaded file (two number columns),
// plus the points the learner clicked in or dragged. Each playground keeps this inside its own state as `data`.

import { clamp, type Domain } from '../components/plot/geometry';
import { CLUSTER_DATASETS, type ClusterDatasetId } from '../ml/clusterData';
import type { Point } from '../ml/linearRegression';

export const DEFAULT_CLUSTER_CAP = 200;
/** Every graph of these lessons uses the same axes. An uploaded file is stretched into them. */
const GRAPH_DOMAIN: Domain = [0, 10];
const SCALED_LOW = 1;
const SCALED_HIGH = 9;

export type CsvPoints = {
  points: Point[];
  /** the names of the two columns */
  names: [string, string];
};

export type ClusterDataState = {
  dataset: ClusterDatasetId;
  /** points the learner clicked in */
  added: Point[];
  /** new places of dragged built-in (or uploaded) points, by index */
  moved: Record<number, Point>;
  /** an uploaded file, already stretched into the graph */
  csv: CsvPoints | null;
};

export type ClusterDataAction =
  | { type: 'setDataset'; dataset: ClusterDatasetId }
  | { type: 'addPoint'; p: Point }
  | { type: 'movePoint'; index: number; p: Point }
  | { type: 'setCsv'; csv: CsvPoints | null }
  | { type: 'clearCsv' };

export const INITIAL_CLUSTER_DATA: ClusterDataState = { dataset: 'blobs', added: [], moved: {}, csv: null };

const basePoints = (state: ClusterDataState): Point[] => state.csv?.points ?? CLUSTER_DATASETS[state.dataset].points;

/** All the points, in a fixed order: built-in or uploaded points first, then the clicked ones. */
export function clusterPointsOf(state: ClusterDataState): Point[] {
  return [...basePoints(state).map((p, index) => state.moved[index] ?? p), ...state.added];
}

export function clusterDomainsOf(_state: ClusterDataState): { xDomain: Domain; yDomain: Domain } {
  return { xDomain: GRAPH_DOMAIN, yDomain: GRAPH_DOMAIN };
}

/** True when the points come from a file: the page then says that both columns were stretched to the same range. */
export function isCsvScaled(state: ClusterDataState): boolean {
  return state.csv !== null;
}

const isPoint = (p: Point) => Number.isFinite(p.x) && Number.isFinite(p.y);
const onGraph = (p: Point): Point => ({ x: clamp(p.x, GRAPH_DOMAIN), y: clamp(p.y, GRAPH_DOMAIN) });

/**
 * At most `limit` of the rows, taken evenly from the whole file and kept in their order.
 * Taking only the first rows would lose whole groups when a file is sorted, which is common.
 */
function spreadOver<T>(rows: T[], limit: number): T[] {
  if (rows.length <= limit) return rows;
  return Array.from({ length: limit }, (_, i) => rows[Math.floor((i * rows.length) / limit)]);
}

/**
 * Moves and stretches a column so that it runs from 1 to 9. All the methods of these lessons measure distances,
 * so a column in thousands would otherwise decide everything. A column with one value only goes to the middle.
 */
function stretch(values: number[]): number[] {
  const low = Math.min(...values);
  const span = Math.max(...values) - low;
  if (!(span > 0)) return values.map(() => (SCALED_LOW + SCALED_HIGH) / 2);
  return values.map((value) => SCALED_LOW + ((SCALED_HIGH - SCALED_LOW) * (value - low)) / span);
}

function intoGraph(points: Point[]): Point[] {
  const xs = stretch(points.map((p) => p.x));
  const ys = stretch(points.map((p) => p.y));
  return points.map((_, i) => ({ x: xs[i], y: ys[i] }));
}

export function reduceClusterData(state: ClusterDataState, action: ClusterDataAction, cap = DEFAULT_CLUSTER_CAP): ClusterDataState {
  switch (action.type) {
    case 'setDataset':
      return { ...INITIAL_CLUSTER_DATA, dataset: action.dataset };
    case 'addPoint':
      if (!isPoint(action.p) || clusterPointsOf(state).length >= cap) return state;
      return { ...state, added: [...state.added, onGraph(action.p)] };
    case 'movePoint': {
      const addedIndex = action.index - basePoints(state).length;
      if (!isPoint(action.p) || !Number.isInteger(action.index) || action.index < 0 || addedIndex >= state.added.length) return state;
      const place = onGraph(action.p);
      if (addedIndex < 0) return { ...state, moved: { ...state.moved, [action.index]: place } };
      return { ...state, added: state.added.map((p, i) => (i === addedIndex ? place : p)) };
    }
    case 'setCsv': {
      const rows = action.csv ? spreadOver(action.csv.points.filter(isPoint), cap) : [];
      if (!action.csv || rows.length === 0) return { ...INITIAL_CLUSTER_DATA, dataset: state.dataset };
      return { ...INITIAL_CLUSTER_DATA, dataset: state.dataset, csv: { names: action.csv.names, points: intoGraph(rows) } };
    }
    case 'clearCsv':
      return { ...INITIAL_CLUSTER_DATA, dataset: state.dataset };
  }
}
