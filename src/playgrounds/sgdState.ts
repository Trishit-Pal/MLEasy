// State and drawing data for the stochastic gradient descent playground.
// Three walkers fit the same line to the same data. They differ only in how many
// points they look at before each step: all of them, a small batch, or just one.

import type { Domain } from '../components/plot/geometry';
import type { PlotHeatmap, PlotPath } from '../components/plot/Plot2D';
import type { PlaygroundMessage } from '../components/plot/PlaygroundFrame';
import { HOURS_SCORE } from '../ml/datasets';
import { lossGrid, type GdRun, type Point } from '../ml/linearRegression';
import { standardize } from '../ml/scaling';
import { runSgd } from '../ml/sgd';

/** The study-hours data with x and y both scaled, so the loss surface is a round bowl and the start loss is 1. */
export const POINTS: Point[] = standardize(HOURS_SCORE)!.points;
export const POINT_COUNT = POINTS.length;

/** The part of the (slope, intercept) plane that the map shows. It holds the start (0, 0) and the best line (0.95, 0). */
export const W_DOMAIN: Domain = [-0.6, 1.8];
export const B_DOMAIN: Domain = [-0.9, 0.9];

export type MethodId = 'all' | 'mini' | 'one';
export const METHODS: { id: MethodId; series: number }[] = [
  { id: 'all', series: 0 },
  { id: 'mini', series: 1 },
  { id: 'one', series: 2 },
];

export type State = { learningRate: number; updates: number; batchSize: number; seed: number; stepIndex: number };
export type Action =
  | { type: 'reset' }
  | { type: 'setLearningRate'; learningRate: number }
  | { type: 'setUpdates'; updates: number }
  | { type: 'setBatchSize'; batchSize: number }
  | { type: 'shuffle' }
  | { type: 'setStepIndex'; i: number };

export const INITIAL: State = { learningRate: 0.05, updates: 100, batchSize: 5, seed: 1, stepIndex: 100 };
const ONE_POINT_SEED_OFFSET = 1000; // the one-point walker shuffles differently from the mini-batch walker

export function reduce(state: State, action: Action): State {
  switch (action.type) {
    case 'reset':
      return INITIAL;
    case 'setLearningRate':
      return { ...state, learningRate: action.learningRate, stepIndex: state.updates };
    case 'setUpdates':
      return { ...state, updates: action.updates, stepIndex: action.updates };
    case 'setBatchSize':
      // 1 and "all the points" already have their own walkers
      return { ...state, batchSize: Math.min(POINT_COUNT - 1, Math.max(2, Math.round(action.batchSize))), stepIndex: state.updates };
    case 'shuffle':
      return { ...state, seed: state.seed + 1, stepIndex: state.updates };
    case 'setStepIndex':
      return { ...state, stepIndex: Math.min(state.updates, Math.max(0, action.i)) };
  }
}

function batchSizeOf(id: MethodId, state: State): number {
  if (id === 'all') return POINT_COUNT;
  return id === 'mini' ? state.batchSize : 1;
}

export function labelOf(id: MethodId, state: State): string {
  if (id === 'all') return `All ${POINT_COUNT} points`;
  return id === 'mini' ? `Mini-batch of ${state.batchSize} points` : 'One point at a time';
}

export type Runs = { id: MethodId; series: number; run: GdRun }[];

/** The slow part: the three walks. Does not depend on the step being looked at. */
export function computeRuns(state: State): Runs {
  return METHODS.map(({ id, series }) => ({
    id,
    series,
    run: runSgd(POINTS, {
      learningRate: state.learningRate,
      updates: state.updates,
      batchSize: batchSizeOf(id, state),
      seed: state.seed + (id === 'one' ? ONE_POINT_SEED_OFFSET : 0),
    }),
  }));
}

/** The loss for every (slope, intercept) on a grid: values[row][column], row 0 = lowest intercept. */
export function lossMap(columns: number, rows: number): PlotHeatmap & { w: number[]; b: number[] } {
  const w = Array.from({ length: columns }, (_, i) => W_DOMAIN[0] + ((W_DOMAIN[1] - W_DOMAIN[0]) * i) / (columns - 1));
  const b = Array.from({ length: rows }, (_, i) => B_DOMAIN[0] + ((B_DOMAIN[1] - B_DOMAIN[0]) * i) / (rows - 1));
  return { values: lossGrid(POINTS, w, b), w, b };
}

export type Row = { id: MethodId; label: string; series: number; lossNow: number; pointsSeen: number; diverged: boolean };

export const START_LOSS = 1; // on scaled data the loss of the flat starting line is exactly 1
const MAX_LOSS_TOP = 3;

export type View = {
  stepIndex: number;
  lastStep: number;
  /** each walk on the map: x = slope, y = intercept */
  paths: PlotPath[];
  /** each walk's loss over time: x = update number, y = loss on all the points */
  lossCurves: PlotPath[];
  paths3d: { x: number[]; y: number[]; z: number[]; series: number; name: string }[];
  rows: Row[];
  /** the top of the loss graph: above the highest loss of any walk, but never so high that the curves go flat */
  lossTop: number;
  message: PlaygroundMessage | null;
};

function listNames(names: string[]): string {
  if (names.length <= 1) return names.join('');
  return `${names.slice(0, -1).join(', ')} and ${names[names.length - 1]}`;
}

export function view(state: State, runs: Runs = computeRuns(state)): View {
  const lastStep = Math.max(0, ...runs.map(({ run }) => run.history.length - 1));
  const stepIndex = Math.min(state.stepIndex, lastStep);

  const paths: PlotPath[] = [];
  const lossCurves: PlotPath[] = [];
  const paths3d: View['paths3d'] = [];
  const rows: Row[] = [];

  for (const { id, series, run } of runs) {
    const shownUpTo = Math.min(stepIndex, run.history.length - 1);
    const walked = run.history.slice(0, shownUpTo + 1);
    const losses = run.losses.slice(0, shownUpTo + 1);
    const label = labelOf(id, state);

    paths.push({ id, points: walked.map((line) => ({ x: line.w, y: line.b })), series, label, headIndex: shownUpTo, thin: id !== 'all' });
    lossCurves.push({ id, points: losses.map((loss, update) => ({ x: update, y: loss })), series, label, headIndex: shownUpTo, thin: true });
    paths3d.push({ x: walked.map((line) => line.w), y: walked.map((line) => line.b), z: losses, series, name: label });
    rows.push({ id, label, series, lossNow: losses[shownUpTo], pointsSeen: shownUpTo * batchSizeOf(id, state), diverged: run.diverged });
  }

  const blownUp = rows.filter((row) => row.diverged).map((row) => `"${row.label}"`);
  const message: PlaygroundMessage | null =
    blownUp.length > 0
      ? { tone: 'warning', text: `The steps got too big and ${listNames(blownUp)} blew up. Try a smaller learning rate.` }
      : null;

  // from the whole runs, not only the steps shown so far, so that the graph does not jump during playback
  const highest = Math.max(START_LOSS, ...runs.flatMap(({ run }) => run.losses.filter(Number.isFinite)));
  const lossTop = Math.min(MAX_LOSS_TOP, highest * 1.1);

  return { stepIndex, lastStep, paths, lossCurves, paths3d, rows, lossTop, message };
}
