// State and drawing data for the k-means lesson: the run played back step by step,
// the regions of the centres, and the inertia for every k (the elbow curve).

import { clamp, type Domain } from '../components/plot/geometry';
import type { PlaygroundMessage } from '../components/plot/PlaygroundFrame';
import type { PlotHeatmap, PlotPoint } from '../components/plot/Plot2D';
import { SHOW_LAST } from '../components/plot/playbackTiming';
import { regionGrid } from '../ml/classData';
import { MAX_CLUSTERS, clusterLook } from '../ml/clusterData';
import { MAX_KMEANS_MOVES, elbowCurve, nearestCentre, runKMeans, type KMeansStep } from '../ml/kmeans';
import type { Point } from '../ml/linearRegression';
import { INITIAL_CLUSTER_DATA, clusterDomainsOf, clusterPointsOf, reduceClusterData, type ClusterDataAction, type ClusterDataState } from './clusterDataState';

export const K_RANGE: Domain = [1, MAX_CLUSTERS];
export const POINT_CAP = 200;
const ELBOW_SEED = 1;
/** A run counts as "stuck in a worse answer" when it ends this much above the best of several careful starts. */
const STUCK_FACTOR = 1.05;

export type StartMethod = 'random' | 'plusplus';

export type State = {
  data: ClusterDataState;
  k: number;
  init: StartMethod;
  seed: number;
  /** starting centres that the learner dragged into place; null = use the start method */
  customCentres: Point[] | null;
  /** which step of the run is shown; clamped to the last step */
  stepIndex: number;
};

export type Action =
  | { type: 'reset' }
  | { type: 'data'; action: ClusterDataAction }
  | { type: 'setK'; k: number }
  | { type: 'setInit'; init: StartMethod }
  | { type: 'newStart' }
  | { type: 'moveCentre'; index: number; p: Point }
  | { type: 'setStepIndex'; i: number };

export const INITIAL: State = { data: INITIAL_CLUSTER_DATA, k: 3, init: 'random', seed: 1, customCentres: null, stepIndex: SHOW_LAST };

/** Every step of k-means for the current data and settings. It does not depend on which step is shown. */
export function computeRun(state: State): KMeansStep[] {
  return runKMeans(clusterPointsOf(state.data), state.k, { init: state.customCentres ?? state.init, seed: state.seed });
}

/** The best inertia found for k = 1 to 6. It depends on the data only. */
export function computeElbow(state: State): number[] {
  return elbowCurve(clusterPointsOf(state.data), K_RANGE[1], ELBOW_SEED);
}

export function reduce(state: State, action: Action): State {
  const fresh = { customCentres: null, stepIndex: SHOW_LAST };
  switch (action.type) {
    case 'reset':
      return INITIAL;
    case 'data':
      return { ...state, ...fresh, data: reduceClusterData(state.data, action.action, POINT_CAP) };
    case 'setK':
      return { ...state, ...fresh, k: Number.isFinite(action.k) ? Math.round(clamp(action.k, K_RANGE)) : state.k };
    case 'setInit':
      return { ...state, ...fresh, init: action.init === 'plusplus' ? 'plusplus' : 'random' };
    case 'newStart':
      return { ...state, ...fresh, seed: state.seed + 1 };
    case 'moveCentre': {
      const steps = computeRun(state);
      if (steps.length === 0 || !Number.isFinite(action.p.x) || !Number.isFinite(action.p.y)) return state;
      const shown = steps[Math.min(state.stepIndex, steps.length - 1)].centres;
      const centreIndex = action.index - clusterPointsOf(state.data).length;
      if (!Number.isInteger(centreIndex) || centreIndex < 0 || centreIndex >= shown.length) return state;
      const { xDomain, yDomain } = clusterDomainsOf(state.data);
      const place = { x: clamp(action.p.x, xDomain), y: clamp(action.p.y, yDomain) };
      // the run starts again from the centres on the screen, with this one at its new place
      return { ...state, customCentres: shown.map((centre, i) => (i === centreIndex ? place : centre)), stepIndex: 0 };
    }
    case 'setStepIndex':
      return { ...state, stepIndex: Number.isFinite(action.i) ? Math.max(0, Math.round(action.i)) : state.stepIndex };
  }
}

export type View = {
  /** the data points first, then one ringed point for every centre (index dataCount + number of the centre) */
  points: PlotPoint[];
  dataCount: number;
  xDomain: Domain;
  yDomain: Domain;
  /** for every place of the graph: the number of the closest centre */
  regions: PlotHeatmap;
  step: number;
  lastStep: number;
  phase: KMeansStep['phase'];
  stepText: string;
  isFinished: boolean;
  inertia: number;
  /** how many points each group has at the shown step */
  groupSizes: number[];
  /** the best inertia that several careful starts reach for this k */
  bestInertia: number;
  /** true when the finished run is clearly worse than that: the start was unlucky */
  isStuck: boolean;
  elbow: Point[];
  /** the place of the current k on the elbow curve */
  elbowHead: number;
  message: PlaygroundMessage | null;
};

export function view(state: State, steps: KMeansStep[] = computeRun(state), elbowValues: number[] = computeElbow(state)): View {
  const data = clusterPointsOf(state.data);
  const { xDomain, yDomain } = clusterDomainsOf(state.data);
  const lastStep = Math.max(0, steps.length - 1);
  const step = Math.min(state.stepIndex, lastStep);
  const shown: KMeansStep = steps[step] ?? { phase: 'start', centres: [], assignments: [], inertia: 0 };
  const end = steps[lastStep] ?? shown;
  const groups = shown.centres.length;
  const groupSizes = shown.centres.map((_, group) => shown.assignments.filter((a) => a === group).length);
  const isFinished = step === lastStep;
  const wasCutOff = steps.filter((s) => s.phase === 'move').length >= MAX_KMEANS_MOVES;

  let stepText = 'Start: the centres are placed. No point has a group yet.';
  if (shown.phase === 'move') stepText = 'Every centre moves to the middle of its points.';
  else if (shown.phase === 'assign' && !isFinished) stepText = 'Every point goes to its closest centre.';
  else if (shown.phase === 'assign') stepText = wasCutOff ? `Stopped after ${MAX_KMEANS_MOVES} moves.` : 'Finished: no point changed its group.';

  const elbowHead = Math.max(0, Math.min(groups, elbowValues.length) - 1);
  // the careful starts of the elbow curve are not sure to find the best answer: this run can be better than all of them
  const bestInertia = Math.min(elbowValues[elbowHead] ?? end.inertia, end.inertia);
  const different = new Set(data.map((p) => `${p.x},${p.y}`)).size;

  let message: PlaygroundMessage | null = null;
  if (different < state.k) {
    message = { tone: 'info', text: `There are only ${different} different points, so there cannot be ${state.k} groups with points in them.` };
  } else if (shown.phase !== 'start' && groupSizes.includes(0)) {
    message = { tone: 'info', text: 'A centre has no points: all the points are closer to another centre. It stays where it is. Try a new random start.' };
  }

  return {
    points: [
      ...data.map((p, i): PlotPoint => {
        const group = shown.assignments[i] ?? -1;
        return group < 0 ? { x: p.x, y: p.y, shape: 'circle' } : { x: p.x, y: p.y, ...clusterLook(group) };
      }),
      ...shown.centres.map((centre, group): PlotPoint => ({ x: centre.x, y: centre.y, ...clusterLook(group), ring: true })),
    ],
    dataCount: data.length,
    xDomain,
    yDomain,
    regions: { kind: 'classes', values: regionGrid((p) => (groups > 0 ? nearestCentre(p, shown.centres) : -1), xDomain, yDomain) },
    step,
    lastStep,
    phase: shown.phase,
    stepText,
    isFinished,
    inertia: shown.inertia,
    groupSizes,
    bestInertia,
    isStuck: end.inertia > bestInertia * STUCK_FACTOR + 1e-9,
    elbow: elbowValues.map((y, i) => ({ x: i + 1, y })),
    elbowHead,
    message,
  };
}
