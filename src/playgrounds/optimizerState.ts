// State and drawing data for the optimizer playground, shared by all six optimization lessons.
// Each lesson passes a config that says which optimizers, surfaces and sliders it uses.
// No drawing code here: reduce() changes the state, computeRuns() does the walking, computePictures() makes the map and
// the 3D grid of the surface, view() says what to draw.

import { clamp, linspace } from '../components/plot/geometry';
import type { PlotHeatmap, PlotPath, PlotPoint } from '../components/plot/Plot2D';
import type { PlaygroundMessage } from '../components/plot/PlaygroundFrame';
import type { Point } from '../ml/linearRegression';
import {
  DEFAULT_HYPER,
  OPTIMIZER_LABELS,
  learningRateAt,
  runOptimizer,
  type Hyper,
  type OptimizerId,
  type OptRun,
  type ScheduleId,
} from '../ml/optimizers';
import { SURFACES, heightGrid, type Surface, type SurfaceId, type Vec2 } from '../ml/surfaces';

export type Control = 'learningRate' | 'momentum' | 'decay' | 'beta1' | 'beta2' | 'steps' | 'schedule';

export type OptimizerConfig = {
  /** the optimizers this lesson offers, in the order they are listed */
  optimizers: OptimizerId[];
  /** the surfaces this lesson offers; the first one is shown first */
  surfaces: SurfaceId[];
  /** which sliders (and the schedule picker) this lesson shows */
  controls: Control[];
  defaults?: Partial<Hyper> & { steps?: number; enabled?: OptimizerId[]; schedule?: ScheduleId };
};

export type State = {
  config: OptimizerConfig;
  surface: SurfaceId;
  start: Vec2;
  hyper: Hyper;
  steps: number;
  schedule: ScheduleId;
  enabled: OptimizerId[];
  stepIndex: number;
};

export type Action =
  | { type: 'reset' }
  | { type: 'setSurface'; surface: SurfaceId }
  | { type: 'setStart'; p: Vec2 }
  | { type: 'setHyper'; key: keyof Hyper; value: number }
  | { type: 'setSteps'; steps: number }
  | { type: 'setSchedule'; schedule: ScheduleId }
  | { type: 'toggleOptimizer'; id: OptimizerId }
  | { type: 'setStepIndex'; i: number };

export const DEFAULT_STEPS = 100;
/** Every optimizer has one colour number, the same in every lesson. */
export const SERIES_OF: Record<OptimizerId, number> = { gd: 0, momentum: 1, nesterov: 2, adagrad: 3, rmsprop: 4, adam: 5 };
/** "Almost at the bottom" = within this share of the drop from the start to the lowest point. */
const NEAR_BOTTOM_SHARE = 0.01;
const LOG_FLOOR = 1e-3; // a log-scale 3D graph cannot show a height of 0
const MAP_COLUMNS = 140;
const MAP_ROWS = 90;
const GRID_3D = 41;

export function initialState(config: OptimizerConfig): State {
  const { steps = DEFAULT_STEPS, enabled = config.optimizers, schedule = 'constant', ...hyper } = config.defaults ?? {};
  const surface = config.surfaces[0];
  return {
    config,
    surface,
    start: SURFACES[surface].start,
    hyper: { ...DEFAULT_HYPER, ...hyper },
    steps,
    schedule,
    enabled,
    stepIndex: steps,
  };
}

export function reduce(state: State, action: Action): State {
  const atEnd = { stepIndex: state.steps }; // after any change, show the end of the new run
  switch (action.type) {
    case 'reset':
      return initialState(state.config);

    case 'setSurface':
      if (!state.config.surfaces.includes(action.surface)) return state;
      return { ...state, ...atEnd, surface: action.surface, start: SURFACES[action.surface].start };

    case 'setStart': {
      const surface = SURFACES[state.surface];
      return { ...state, ...atEnd, start: { x: clamp(action.p.x, surface.xDomain), y: clamp(action.p.y, surface.yDomain) } };
    }

    case 'setHyper':
      return { ...state, ...atEnd, hyper: { ...state.hyper, [action.key]: action.value } };
    case 'setSteps':
      return { ...state, steps: action.steps, stepIndex: action.steps };
    case 'setSchedule':
      return { ...state, ...atEnd, schedule: action.schedule };

    case 'toggleOptimizer': {
      if (!state.config.optimizers.includes(action.id)) return state;
      const isOn = state.enabled.includes(action.id);
      if (isOn && state.enabled.length === 1) return state; // something must always be drawn
      const wanted = isOn ? state.enabled.filter((id) => id !== action.id) : [...state.enabled, action.id];
      return { ...state, ...atEnd, enabled: state.config.optimizers.filter((id) => wanted.includes(id)) };
    }

    case 'setStepIndex':
      return { ...state, stepIndex: Math.min(state.steps, Math.max(0, action.i)) };
  }
}

const lowestCache = new Map<SurfaceId, number>();
/** The lowest height on the surface (found on a fine grid, which is exact enough for "almost at the bottom"). */
function lowestHeight(surface: Surface): number {
  if (!lowestCache.has(surface.id)) {
    const grid = heightGrid(surface, 161, 161);
    let lowest = Infinity;
    for (const row of grid) {
      for (const v of row) {
        if (v < lowest) lowest = v;
      }
    }
    lowestCache.set(surface.id, lowest);
  }
  return lowestCache.get(surface.id)!;
}

export type Pictures = { map: PlotHeatmap; grid3d: { x: number[]; y: number[]; z: number[][] } };

/** The map seen from above and the grid of the 3D graph. They depend on the surface only, not on the walks. */
export function computePictures(state: Pick<State, 'surface'>): Pictures {
  const surface = SURFACES[state.surface];
  const floor = surface.scale === 'log' ? LOG_FLOOR : -Infinity;
  return {
    map: { values: heightGrid(surface, MAP_COLUMNS, MAP_ROWS), scale: surface.scale },
    grid3d: {
      x: linspace(surface.xDomain[0], surface.xDomain[1], GRID_3D),
      y: linspace(surface.yDomain[0], surface.yDomain[1], GRID_3D),
      z: heightGrid(surface, GRID_3D, GRID_3D).map((row) => row.map((value) => Math.max(value, floor))),
    },
  };
}

export type Runs = { id: OptimizerId; run: OptRun }[];

/** The slow part: every switched-on optimizer walks the surface. Does not depend on the step being looked at. */
export function computeRuns(state: State): Runs {
  const surface = SURFACES[state.surface];
  return state.enabled.map((id) => ({
    id,
    run: runOptimizer(id, surface.grad, surface.f, state.start, state.hyper, state.steps, state.schedule),
  }));
}

export type Row = {
  id: OptimizerId;
  label: string;
  series: number;
  /** height at the shown step */
  valueNow: number;
  /** the step at which it first got almost to the bottom, in the whole run; null if it never did */
  reachedAt: number | null;
  diverged: boolean;
};

/** The text for "almost at the bottom after ...": correct for 0 steps, 1 step and many steps. */
export function reachedLabel(reachedAt: number | null, diverged: boolean): string {
  if (diverged) return 'blew up';
  if (reachedAt === null) return 'not reached';
  if (reachedAt === 0) return 'at the start';
  return reachedAt === 1 ? '1 step' : `${reachedAt} steps`;
}

export type View = {
  stepIndex: number;
  lastStep: number;
  paths: PlotPath[];
  paths3d: { x: number[]; y: number[]; z: number[]; series: number; name: string }[];
  rows: Row[];
  message: PlaygroundMessage | null;
  /** the learning rate used at each step, for the schedule graph */
  rates: Point[];
  /** the square at the start of the walks */
  startMarker: PlotPoint[];
  /** the schedule graph: the learning rates, with a mark at the shown step */
  ratePath: PlotPath[];
};

function listNames(names: string[]): string {
  if (names.length <= 1) return names.join('');
  return `${names.slice(0, -1).join(', ')} and ${names[names.length - 1]}`;
}

export function view(state: State, runs: Runs = computeRuns(state)): View {
  const surface = SURFACES[state.surface];
  const lastStep = Math.max(0, ...runs.map(({ run }) => run.path.length - 1));
  const stepIndex = Math.min(state.stepIndex, lastStep);
  const zFloor = surface.scale === 'log' ? LOG_FLOOR : -Infinity;

  const paths: PlotPath[] = [];
  const paths3d: View['paths3d'] = [];
  const rows: Row[] = [];

  for (const { id, run } of runs) {
    const shownUpTo = Math.min(stepIndex, run.path.length - 1);
    const walked = run.path.slice(0, shownUpTo + 1);
    const series = SERIES_OF[id];
    const label = OPTIMIZER_LABELS[id];

    paths.push({ id, points: walked, series, label, headIndex: shownUpTo });
    paths3d.push({
      x: walked.map((p) => p.x),
      y: walked.map((p) => p.y),
      z: run.values.slice(0, shownUpTo + 1).map((value) => Math.max(value, zFloor)),
      series,
      name: label,
    });

    const lowest = lowestHeight(surface);
    const nearBottom = lowest + NEAR_BOTTOM_SHARE * (run.values[0] - lowest);
    const reached = run.values.findIndex((value) => value <= nearBottom);
    rows.push({ id, label, series, valueNow: run.values[shownUpTo], reachedAt: reached === -1 ? null : reached, diverged: run.diverged });
  }

  const blownUp = rows.filter((row) => row.diverged).map((row) => row.label);
  const message: PlaygroundMessage | null =
    blownUp.length > 0
      ? { tone: 'warning', text: `The steps got too big and ${listNames(blownUp)} blew up. Try a smaller learning rate.` }
      : null;

  const rates = Array.from({ length: state.steps }, (_, step) => ({
    x: step,
    y: learningRateAt(state.schedule, state.hyper.learningRate, step, state.steps),
  }));

  return {
    stepIndex,
    lastStep,
    paths,
    paths3d,
    rows,
    message,
    rates,
    startMarker: [{ ...state.start, shape: 'square' as const }],
    ratePath: [{ id: 'rate', points: rates, series: 0, label: '', headIndex: Math.min(stepIndex, rates.length - 1) }],
  };
}
