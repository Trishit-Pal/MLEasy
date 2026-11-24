// The data part of every classification playground: a built-in dataset or an uploaded file,
// plus the points the learner clicked in or dragged. Each playground keeps this inside its own state as `data`.

import { clamp, paddedDomain, type Domain } from '../components/plot/geometry';
import { CLASS_DATASETS, type ClassDatasetId, type Labelled } from '../ml/classData';
import type { Point } from '../ml/linearRegression';

export const DEFAULT_CAP = 200;
/** The shape of each class on the graph: class k is drawn as CLASS_SHAPES[k], so colour is never the only sign. */
export const CLASS_SHAPES = ['circle', 'square', 'triangle', 'diamond'] as const;
const BUILT_IN_DOMAIN: Domain = [0, 10];

export type CsvClasses = {
  points: Labelled[];
  /** the names of the two input columns and of the label column */
  names: [string, string, string];
  /** classNames[label] is the text that the file used for that class */
  classNames: string[];
};

export type DataState = {
  dataset: ClassDatasetId;
  /** points the learner clicked in */
  added: Labelled[];
  /** new places of dragged built-in (or uploaded) points, by index */
  moved: Record<number, Point>;
  /** the class that the next clicked point gets */
  addLabel: number;
  csv: CsvClasses | null;
};

export type DataAction =
  | { type: 'setDataset'; dataset: ClassDatasetId }
  | { type: 'addPoint'; p: Point }
  | { type: 'movePoint'; index: number; p: Point }
  | { type: 'setAddLabel'; label: number }
  | { type: 'setCsv'; csv: CsvClasses | null }
  | { type: 'clearCsv' };

export const INITIAL_DATA: DataState = { dataset: 'overlap', added: [], moved: {}, addLabel: 0, csv: null };

const SHAPE_NAMES = ['circles', 'squares', 'triangles', 'diamonds'];
const COLOUR_NAMES = ['blue', 'orange', 'green', 'pink'];

/** The name of a class as shown to the learner: the text from an uploaded file, or "group A (blue circles)". */
export function className(data: DataState, label: number): string {
  const marks = `${COLOUR_NAMES[label]} ${SHAPE_NAMES[label]}`;
  return data.csv ? `${data.csv.classNames[label]} (${marks})` : `group ${'ABCD'[label]} (${marks})`;
}

const basePoints = (state: DataState): Labelled[] => state.csv?.points ?? CLASS_DATASETS[state.dataset].points;

/** How many classes the current data has (a file brings its own classes). */
export function classesOf(state: DataState): number {
  return state.csv ? state.csv.classNames.length : CLASS_DATASETS[state.dataset].classes;
}

/** All the points to learn from, in a fixed order: built-in or uploaded points first, then the clicked ones. */
export function pointsOf(state: DataState): Labelled[] {
  const base = basePoints(state).map((p, index) => (state.moved[index] ? { ...state.moved[index], label: p.label } : p));
  return [...base, ...state.added];
}

/** The axes of the graph. Built-in data always uses 0 to 10; an uploaded file gets axes that fit its numbers. */
export function domainsOf(state: DataState): { xDomain: Domain; yDomain: Domain } {
  if (!state.csv) return { xDomain: BUILT_IN_DOMAIN, yDomain: BUILT_IN_DOMAIN };
  return {
    xDomain: paddedDomain(state.csv.points.map((p) => p.x)),
    yDomain: paddedDomain(state.csv.points.map((p) => p.y)),
  };
}

/** The middle of the graph: where a new probe point starts. */
export function centreOf(state: DataState): Point {
  const { xDomain, yDomain } = domainsOf(state);
  return { x: (xDomain[0] + xDomain[1]) / 2, y: (yDomain[0] + yDomain[1]) / 2 };
}

/** A place kept on the graph: each coordinate clamped into its axis. */
export function onGraph(state: DataState, p: Point): Point {
  const { xDomain, yDomain } = domainsOf(state);
  return { x: clamp(p.x, xDomain), y: clamp(p.y, yDomain) };
}

/** Whether the action brings other data (another dataset, a file, or no file any more), so the probe goes back to the centre. */
export function isNewDataAction(action: DataAction): boolean {
  return action.type === 'setDataset' || action.type === 'setCsv' || action.type === 'clearCsv';
}

/**
 * At most `limit` of the rows, taken evenly from the whole file and kept in their order.
 * Taking only the first rows would lose whole groups when a file is sorted by group, which is common.
 */
function spreadOver<T>(rows: T[], limit: number): T[] {
  if (rows.length <= limit) return rows;
  return Array.from({ length: limit }, (_, i) => rows[Math.floor((i * rows.length) / limit)]);
}

export function reduceData(state: DataState, action: DataAction, cap = DEFAULT_CAP): DataState {
  switch (action.type) {
    case 'setDataset':
      return { ...INITIAL_DATA, dataset: action.dataset };
    case 'addPoint':
      if (pointsOf(state).length >= cap) return state;
      return { ...state, added: [...state.added, { ...onGraph(state, action.p), label: state.addLabel }] };
    case 'movePoint': {
      const baseLength = basePoints(state).length;
      const addedIndex = action.index - baseLength;
      if (!Number.isInteger(action.index) || action.index < 0 || addedIndex >= state.added.length) return state;
      const place = onGraph(state, action.p);
      if (addedIndex < 0) return { ...state, moved: { ...state.moved, [action.index]: place } };
      return { ...state, added: state.added.map((p, i) => (i === addedIndex ? { ...place, label: p.label } : p)) };
    }
    case 'setAddLabel': {
      const isKnown = Number.isInteger(action.label) && action.label >= 0 && action.label < classesOf(state);
      return { ...state, addLabel: isKnown ? action.label : 0 };
    }
    case 'setCsv':
      if (!action.csv) return { ...INITIAL_DATA, dataset: state.dataset };
      return { ...INITIAL_DATA, dataset: state.dataset, csv: { ...action.csv, points: spreadOver(action.csv.points, cap) } };
    case 'clearCsv':
      return { ...INITIAL_DATA, dataset: state.dataset };
  }
}
