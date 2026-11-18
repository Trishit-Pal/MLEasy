// Everything the Linear regression playground knows and shows, with no drawing code.
// reduce() changes the state; view() works out what to draw from it. Both are pure, so they are easy to test.

import { paddedDomain, type Domain } from '../components/plot/geometry';
import type { PlotPoint } from '../components/plot/Plot2D';
import type { PlaygroundMessage } from '../components/plot/PlaygroundFrame';
import { HOURS_SCORE, generate, type GeneratorId } from '../ml/datasets';
import {
  dataProblem,
  fitExact,
  lossGrid,
  runGradientDescent,
  type DataProblem,
  type GdRun,
  type Line,
  type Point,
} from '../ml/linearRegression';
import { standardizeX, type Scaler } from '../ml/scaling';

export type Source =
  | { kind: 'hours-score' }
  | { kind: 'generated'; id: GeneratorId }
  | { kind: 'csv'; xName: string; yName: string; notice: string };

export type State = {
  source: Source;
  basePoints: Point[];
  addedPoints: Point[];
  /** true after a click that could not add a point because the graph is full */
  addRefused: boolean;
  n: number;
  noise: number;
  seed: number;
  learningRate: number;
  steps: number;
  scaleInputs: boolean;
  showErrors: boolean;
  showBest: boolean;
  stepIndex: number;
  xDomain: Domain;
  yDomain: Domain;
  xLabel: string;
  yLabel: string;
};

export type Action =
  | { type: 'reset' }
  | { type: 'pickSource'; source: Source; csvPoints?: Point[] }
  | { type: 'setN'; n: number }
  | { type: 'setNoise'; noise: number }
  | { type: 'newRandomData' }
  | { type: 'addPoint'; p: Point }
  | { type: 'movePoint'; index: number; p: Point }
  | { type: 'setLearningRate'; v: number }
  | { type: 'setSteps'; v: number }
  | { type: 'toggle'; key: 'scaleInputs' | 'showErrors' | 'showBest' }
  | { type: 'setStepIndex'; i: number };

export const MAX_POINTS = 200;
export const DEFAULTS = { n: 30, noise: 4, learningRate: 0.05, steps: 200 };
const GRID_SIZE = 41;
const GRID_PAD_FRACTION = 0.3;
const GRID_MIN_PAD = 1;

const MESSAGES: Record<Exclude<DataProblem, null>, string> = {
  empty: 'There are no points yet. Click on the graph to add some.',
  'one-point': 'One point is not enough. Many different lines pass through one point. Add another.',
  'same-x': 'All the points have the same x value, so a line cannot tell how y changes with x. Move a point left or right.',
};
const BLOW_UP = 'The steps got too big and the model blew up. Try a smaller learning rate.';
const GRAPH_FULL = 'The graph is full, so no more points can be added. Press Reset to start again.';
const SCALED_NOTE =
  'The 3D graph uses the scaled input, so its slope and intercept are not the same numbers as in the top graph. The loss is the same.';

/**
 * The range of the answer axis. 0 is included when it is near the data, so the starting
 * line (slope 0, intercept 0) can be seen. Data far from 0 is not squeezed to make room for it.
 */
function answerAxis(ys: number[]): Domain {
  const finite = ys.filter(Number.isFinite);
  if (finite.length === 0) return paddedDomain([0]);
  const low = Math.min(...finite);
  const high = Math.max(...finite);
  const span = high - low || 1;
  const gapToZero = low > 0 ? low : high < 0 ? -high : 0;
  return paddedDomain(gapToZero <= span ? [...finite, 0] : finite);
}

function labelsFor(source: Source): { xLabel: string; yLabel: string } {
  if (source.kind === 'hours-score') return { xLabel: 'Hours studied', yLabel: 'Exam score' };
  if (source.kind === 'csv') return { xLabel: source.xName, yLabel: source.yName };
  return { xLabel: 'x (input)', yLabel: 'y (answer)' };
}

/** New data: drop added points, fit the axes to the data, and show the end of training. */
function withData(state: State, source: Source, basePoints: Point[]): State {
  return {
    ...state,
    ...labelsFor(source),
    source,
    basePoints,
    addedPoints: [],
    addRefused: false,
    xDomain: paddedDomain(basePoints.map((p) => p.x)),
    yDomain: answerAxis(basePoints.map((p) => p.y)),
    stepIndex: state.steps,
  };
}

function regenerate(state: State): State {
  if (state.source.kind !== 'generated') return state;
  return withData(state, state.source, generate(state.source.id, state.n, state.noise, state.seed));
}

export const INITIAL: State = withData(
  {
    source: { kind: 'hours-score' },
    basePoints: [],
    addedPoints: [],
    addRefused: false,
    n: DEFAULTS.n,
    noise: DEFAULTS.noise,
    seed: 1,
    learningRate: DEFAULTS.learningRate,
    steps: DEFAULTS.steps,
    scaleInputs: false,
    showErrors: false,
    showBest: true,
    stepIndex: DEFAULTS.steps,
    xDomain: [0, 1],
    yDomain: [0, 1],
    xLabel: '',
    yLabel: '',
  },
  { kind: 'hours-score' },
  HOURS_SCORE,
);

export function reduce(state: State, action: Action): State {
  switch (action.type) {
    case 'reset':
      return INITIAL;

    case 'pickSource': {
      const { source } = action;
      // Uploaded numbers are often large, so scaling starts switched on for a file.
      // Picking another dataset of the same kind (or other columns of the file) keeps the learner's choice.
      const isSameKind = source.kind === state.source.kind;
      const next = { ...state, scaleInputs: isSameKind ? state.scaleInputs : source.kind === 'csv' };
      if (source.kind === 'hours-score') return withData(next, source, HOURS_SCORE);
      if (source.kind === 'csv') return withData(next, source, action.csvPoints ?? []);
      return regenerate({ ...next, source });
    }

    case 'setN':
      return regenerate({ ...state, n: action.n });
    case 'setNoise':
      return regenerate({ ...state, noise: action.noise });
    case 'newRandomData':
      return regenerate({ ...state, seed: state.seed + 1 });

    case 'addPoint':
      if (state.basePoints.length + state.addedPoints.length >= MAX_POINTS) return { ...state, addRefused: true };
      return { ...state, addedPoints: [...state.addedPoints, action.p], stepIndex: state.steps };

    case 'movePoint': {
      const baseCount = state.basePoints.length;
      const replace = (points: Point[], index: number) => points.map((p, i) => (i === index ? action.p : p));
      return action.index < baseCount
        ? { ...state, basePoints: replace(state.basePoints, action.index), stepIndex: state.steps }
        : { ...state, addedPoints: replace(state.addedPoints, action.index - baseCount), stepIndex: state.steps };
    }

    case 'setLearningRate':
      return { ...state, learningRate: action.v, stepIndex: state.steps };
    case 'setSteps':
      return { ...state, steps: action.v, stepIndex: action.v };

    case 'toggle': {
      const flipped = { ...state, [action.key]: !state[action.key] };
      return action.key === 'scaleInputs' ? { ...flipped, stepIndex: state.steps } : flipped;
    }

    case 'setStepIndex':
      return { ...state, stepIndex: Math.min(state.steps, Math.max(0, action.i)) };
  }
}

/** The slow part: training and the loss surface. It does not depend on which step is being looked at. */
export type Fit = {
  points: PlotPoint[];
  problem: DataProblem;
  scaler: Scaler | null;
  run: GdRun | null;
  /** best line in the same units the training ran in (scaled or not) */
  bestInFitUnits: Line | null;
  grid: { w: number[]; b: number[]; z: number[][] } | null;
  /** how many steps of the run stay on the surface (a run that blows up leaves it) */
  stepsOnSurface: number;
};

function linspace(from: number, to: number, count: number): number[] {
  return Array.from({ length: count }, (_, i) => from + ((to - from) * i) / (count - 1));
}

function axisValues(values: number[]): number[] {
  const low = Math.min(...values);
  const high = Math.max(...values);
  const pad = Math.max((high - low) * GRID_PAD_FRACTION, GRID_MIN_PAD);
  return linspace(low - pad, high + pad, GRID_SIZE);
}

export function computeFit(state: State): Fit {
  const raw = [...state.basePoints, ...state.addedPoints];
  const points: PlotPoint[] = [
    ...state.basePoints.map((p) => ({ ...p, kind: 'data' as const })),
    ...state.addedPoints.map((p) => ({ ...p, kind: 'added' as const })),
  ];
  const problem = dataProblem(raw);
  if (problem) return { points, problem, scaler: null, run: null, bestInFitUnits: null, grid: null, stepsOnSurface: 0 };

  const scaler = state.scaleInputs ? standardizeX(raw) : null; // null also when the input has no spread to scale
  const fitPoints = scaler ? scaler.points : raw;
  const run = runGradientDescent(fitPoints, { learningRate: state.learningRate, steps: state.steps });
  const best = fitExact(fitPoints)!;

  // The surface covers the start, the best line, and every step that did not climb above the starting loss.
  // A run that is blowing up climbs out of the bowl; those steps are left off so the bowl stays readable.
  const startLoss = run.losses[0];
  const firstOutside = run.losses.findIndex((loss) => loss > startLoss);
  const stepsOnSurface = firstOutside === -1 ? run.history.length : firstOutside;
  const onSurface = run.history.slice(0, stepsOnSurface);
  const w = axisValues([best.w, ...onSurface.map((line) => line.w)]);
  const b = axisValues([best.b, ...onSurface.map((line) => line.b)]);

  return { points, problem, scaler, run, bestInFitUnits: best, grid: { w, b, z: lossGrid(fitPoints, w, b) }, stepsOnSurface };
}

export type View = {
  points: PlotPoint[];
  run: GdRun | null;
  /** the step being shown, never past the end of the run */
  stepIndex: number;
  lastStep: number;
  /** the line at the shown step, in the units of the real data */
  current: Line | null;
  best: Line | null;
  loss: number | null;
  message: PlaygroundMessage | null;
  surface: {
    w: number[];
    b: number[];
    z: number[][];
    path: { x: number[]; y: number[]; z: number[] };
    marker: { x: number; y: number; z: number } | null;
  } | null;
  spaceNote: string | null;
};

/** What to draw. Pass a ready-made `fit` to avoid training again when only the shown step changed. */
export function view(state: State, fit: Fit = computeFit(state)): View {
  const { points, run, scaler, grid } = fit;
  if (fit.problem || !run || !grid || !fit.bestInFitUnits) {
    const text = MESSAGES[fit.problem ?? 'empty'];
    return {
      points,
      run: null,
      stepIndex: 0,
      lastStep: 0,
      current: null,
      best: null,
      loss: null,
      message: { tone: 'info', text },
      surface: null,
      spaceNote: null,
    };
  }

  const lastStep = run.history.length - 1;
  const stepIndex = Math.min(state.stepIndex, lastStep);
  const toReal = (line: Line) => (scaler ? scaler.toOriginal(line) : line);
  const shown = run.history[stepIndex];

  const pathLength = Math.min(stepIndex + 1, fit.stepsOnSurface);
  const walked = run.history.slice(0, pathLength);

  let message: PlaygroundMessage | null = null;
  if (run.diverged) message = { tone: 'warning', text: BLOW_UP };
  else if (state.addRefused) message = { tone: 'info', text: GRAPH_FULL };
  else if (state.source.kind === 'csv' && state.source.notice) message = { tone: 'info', text: state.source.notice };

  return {
    points,
    run,
    stepIndex,
    lastStep,
    current: toReal(shown),
    best: toReal(fit.bestInFitUnits),
    loss: run.losses[stepIndex],
    message,
    surface: {
      ...grid,
      path: { x: walked.map((line) => line.w), y: walked.map((line) => line.b), z: run.losses.slice(0, pathLength) },
      marker: stepIndex < fit.stepsOnSurface ? { x: shown.w, y: shown.b, z: run.losses[stepIndex] } : null,
    },
    spaceNote: scaler ? SCALED_NOTE : null,
  };
}
