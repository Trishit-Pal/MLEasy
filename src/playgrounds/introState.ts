// State and drawing data for the "What is machine learning?" playground.
// One graph, three kinds of learning: predict a number, choose a group, find groups.

import { clamp, type Domain } from '../components/plot/geometry';
import type { PlotHeatmap, PlotPoint } from '../components/plot/Plot2D';
import { SHOW_LAST } from '../components/plot/playbackTiming';
import { fitExact, type Line, type Point } from '../ml/linearRegression';
import { gaussian, mulberry32 } from '../ml/rng';
import { kMeans, nearestMean, type Labelled } from '../ml/simpleModels';

export const X_DOMAIN: Domain = [0, 10];
export const Y_DOMAIN: Domain = [0, 10];
const MAX_ADDED = 100;
const REGION_CELLS = 60;
const GROUP_SHAPES = ['circle', 'square', 'triangle', 'diamond'] as const;

export type Mode = 'number' | 'group' | 'clusters';

function blob(centre: Point, spread: number, count: number, rand: () => number): Point[] {
  return Array.from({ length: count }, () => ({
    x: clamp(centre.x + spread * gaussian(rand), X_DOMAIN),
    y: clamp(centre.y + spread * gaussian(rand), Y_DOMAIN),
  }));
}

// The built-in examples are made once, with fixed seeds, so every visitor sees the same picture.
const numberRand = mulberry32(11);
const NUMBER_POINTS: Point[] = Array.from({ length: 20 }, () => {
  const x = 0.5 + 9 * numberRand();
  return { x, y: clamp(1 + 0.8 * x + 0.8 * gaussian(numberRand), Y_DOMAIN) };
});

const groupRand = mulberry32(12);
const GROUP_POINTS: Labelled[] = [
  ...blob({ x: 3, y: 3 }, 1, 15, groupRand).map((p) => ({ ...p, label: 0 })),
  ...blob({ x: 7, y: 6.5 }, 1, 15, groupRand).map((p) => ({ ...p, label: 1 })),
];

const clusterRand = mulberry32(13);
const CLUSTER_POINTS: Point[] = [
  ...blob({ x: 2.5, y: 7.5 }, 0.8, 12, clusterRand),
  ...blob({ x: 7.5, y: 7 }, 0.8, 12, clusterRand),
  ...blob({ x: 5, y: 2.5 }, 0.8, 12, clusterRand),
];

export type State = {
  mode: Mode;
  /** the point (or, in "number" mode, the input) that the model is asked about */
  probe: Point;
  /** points the learner clicked in; in "group" mode each one has the group chosen at that moment */
  added: Labelled[];
  /** "group" mode: the group that a clicked point is added to */
  addGroup: number;
  /** "clusters" mode: how many groups to look for */
  k: number;
  /** "clusters" mode: which step of k-means is shown */
  step: number;
};

export type Action =
  | { type: 'reset' }
  | { type: 'setMode'; mode: Mode }
  | { type: 'moveProbe'; p: Point }
  | { type: 'addPoint'; p: Point }
  | { type: 'setAddGroup'; group: number }
  | { type: 'setK'; k: number }
  | { type: 'setStep'; step: number };

export const INITIAL: State = { mode: 'number', probe: { x: 5, y: 5 }, added: [], addGroup: 0, k: 3, step: SHOW_LAST };
/** Chosen so that, with 3 groups, k-means needs 6 steps and ends with the three right groups: a good run to play back. */
const KMEANS_SEED = 30;

const onGraph = (p: Point): Point => ({ x: clamp(p.x, X_DOMAIN), y: clamp(p.y, Y_DOMAIN) });

export function reduce(state: State, action: Action): State {
  switch (action.type) {
    case 'reset':
      return INITIAL;
    case 'setMode':
      return { ...state, mode: action.mode, added: [], step: SHOW_LAST }; // each mode starts with its own examples only
    case 'moveProbe':
      return { ...state, probe: onGraph(action.p) };
    case 'addPoint':
      if (state.added.length >= MAX_ADDED) return state;
      return { ...state, added: [...state.added, { ...onGraph(action.p), label: state.addGroup }], step: SHOW_LAST };
    case 'setAddGroup':
      return { ...state, addGroup: action.group === 1 ? 1 : 0 };
    case 'setK':
      return { ...state, k: Math.min(4, Math.max(2, Math.round(action.k))), step: SHOW_LAST };
    case 'setStep':
      return { ...state, step: Math.max(0, Math.round(action.step)) };
  }
}

export type View = {
  points: PlotPoint[];
  // ---- predict a number ----
  line: Line | null;
  /** the model's answer for the input probe.x */
  prediction: number | null;
  // ---- choose a group ----
  /** for every small cell of the graph, the group a point there would get */
  regions: PlotHeatmap | null;
  means: Point[];
  predictedGroup: number | null;
  // ---- find groups ----
  centres: Point[];
  step: number;
  lastStep: number;
};

const EMPTY = { line: null, prediction: null, regions: null, means: [], predictedGroup: null, centres: [], step: 0, lastStep: 0 };

export function view(state: State): View {
  if (state.mode === 'number') {
    const all = [...NUMBER_POINTS, ...state.added];
    const line = fitExact(all);
    return {
      ...EMPTY,
      points: [...NUMBER_POINTS.map((p) => ({ ...p })), ...state.added.map((p) => ({ x: p.x, y: p.y, kind: 'added' as const }))],
      line,
      prediction: line ? line.w * state.probe.x + line.b : null,
    };
  }

  if (state.mode === 'group') {
    const all = [...GROUP_POINTS, ...state.added];
    const model = nearestMean(all);
    const cell = (index: number, domain: Domain) => domain[0] + ((domain[1] - domain[0]) * (index + 0.5)) / REGION_CELLS;
    return {
      ...EMPTY,
      points: all.map((p) => ({ x: p.x, y: p.y, series: p.label, shape: GROUP_SHAPES[p.label] })),
      regions: model && {
        kind: 'classes',
        values: Array.from({ length: REGION_CELLS }, (_, row) =>
          Array.from({ length: REGION_CELLS }, (_, column) => model.predict({ x: cell(column, X_DOMAIN), y: cell(row, Y_DOMAIN) })),
        ),
      },
      means: model ? model.means : [],
      predictedGroup: model ? model.predict(state.probe) : null,
    };
  }

  const all = [...CLUSTER_POINTS, ...state.added];
  const run = kMeans(all, state.k, KMEANS_SEED);
  const lastStep = Math.max(0, run.length - 1);
  const step = Math.min(state.step, lastStep);
  const shown = run[step];
  return {
    ...EMPTY,
    points: all.map((p, i) => ({ x: p.x, y: p.y, series: shown.assignments[i], shape: GROUP_SHAPES[shown.assignments[i]] })),
    centres: shown.centres,
    step,
    lastStep,
  };
}
