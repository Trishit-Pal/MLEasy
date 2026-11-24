// State and drawing data for the DBSCAN lesson: clusters grown from core point to core point,
// a probe circle that shows what "dense" means, and the curve that helps to choose the radius.

import { clamp, type Domain } from '../components/plot/geometry';
import type { PlaygroundMessage } from '../components/plot/PlaygroundFrame';
import type { PlotPoint } from '../components/plot/Plot2D';
import { SHOW_LAST } from '../components/plot/playbackTiming';
import { clusterLook } from '../ml/clusterData';
import { dbscan, kDistances, type DbscanResult } from '../ml/dbscan';
import type { Point } from '../ml/linearRegression';
import { INITIAL_CLUSTER_DATA, clusterDomainsOf, clusterPointsOf, reduceClusterData, type ClusterDataAction, type ClusterDataState } from './clusterDataState';

export const EPS_RANGE: Domain = [0.1, 3];
export const MIN_POINTS_RANGE: Domain = [1, 15];
export const POINT_CAP = 200;
const CIRCLE_CORNERS = 48;

export type State = {
  data: ClusterDataState;
  /** the radius of the neighbourhood of a point */
  eps: number;
  /** a core point has at least this many points within its radius, itself included */
  minPoints: number;
  /** a movable place whose neighbourhood is drawn as a circle */
  probe: Point;
  /** how many points have got their cluster in the playback; clamped to the last step */
  stepIndex: number;
};

export type Action =
  | { type: 'reset' }
  | { type: 'data'; action: ClusterDataAction }
  | { type: 'setEps'; eps: number }
  | { type: 'setMinPoints'; minPoints: number }
  | { type: 'moveProbe'; p: Point }
  | { type: 'setStepIndex'; i: number };

export const INITIAL: State = { data: { ...INITIAL_CLUSTER_DATA, dataset: 'moons' }, eps: 1.1, minPoints: 4, probe: { x: 5, y: 5 }, stepIndex: SHOW_LAST };

export function reduce(state: State, action: Action): State {
  switch (action.type) {
    case 'reset':
      return INITIAL;
    case 'data':
      return { ...state, data: reduceClusterData(state.data, action.action, POINT_CAP), stepIndex: SHOW_LAST };
    case 'setEps':
      return { ...state, eps: Number.isFinite(action.eps) ? clamp(action.eps, EPS_RANGE) : state.eps, stepIndex: SHOW_LAST };
    case 'setMinPoints':
      return { ...state, minPoints: Number.isFinite(action.minPoints) ? Math.round(clamp(action.minPoints, MIN_POINTS_RANGE)) : state.minPoints, stepIndex: SHOW_LAST };
    case 'moveProbe': {
      if (!Number.isFinite(action.p.x) || !Number.isFinite(action.p.y)) return state;
      const { xDomain, yDomain } = clusterDomainsOf(state.data);
      return { ...state, probe: { x: clamp(action.p.x, xDomain), y: clamp(action.p.y, yDomain) } };
    }
    case 'setStepIndex':
      return { ...state, stepIndex: Number.isFinite(action.i) ? Math.max(0, Math.round(action.i)) : state.stepIndex };
  }
}

/** The clusters for the current data and settings. They do not depend on the probe or on the playback step. */
export function computeRun(state: State): DbscanResult {
  return dbscan(clusterPointsOf(state.data), state.eps, state.minPoints);
}

export type View = {
  /** the data points, then the probe as the last point */
  points: PlotPoint[];
  probeIndex: number;
  xDomain: Domain;
  yDomain: Domain;
  step: number;
  lastStep: number;
  stepText: string;
  clusters: number;
  /** the sizes of the clusters, in the order in which they were found */
  sizes: number[];
  coreCount: number;
  borderCount: number;
  noiseCount: number;
  /** the circle of the chosen radius around the probe, as a closed line */
  probeCircle: Point[];
  /** how many data points lie inside that circle */
  probeCount: number;
  /** would a data point at the place of the probe be a core point? (it would count itself) */
  probeIsDense: boolean;
  /** for every point the distance to its k-th closest other point, sorted: x = position, y = distance */
  distanceCurve: Point[];
  /** k of that curve: the number of OTHER points a core point needs within its radius */
  neighbourRank: number;
  epsLine: Point[];
  distanceTop: number;
  message: PlaygroundMessage | null;
};

export function view(state: State, run: DbscanResult = computeRun(state)): View {
  const data = clusterPointsOf(state.data);
  const { xDomain, yDomain } = clusterDomainsOf(state.data);
  const lastStep = run.order.length;
  const step = Math.min(state.stepIndex, lastStep);
  const isFinished = step === lastStep;
  const reached = new Set(run.order.slice(0, step).map((entry) => entry.point));
  const count = (kind: DbscanResult['kinds'][number]) => run.kinds.filter((k) => k === kind).length;
  const noiseCount = count('noise');

  let stepText = 'No point has a cluster yet.';
  if (isFinished) {
    stepText = `Finished: ${run.clusters} ${run.clusters === 1 ? 'cluster' : 'clusters'}, ${noiseCount} noise ${noiseCount === 1 ? 'point' : 'points'}.`;
  } else if (step > 0) {
    const latest = run.order[step - 1];
    stepText = latest.from === null ? `A new cluster starts at a core point (cluster ${latest.cluster + 1}).` : `A point within the radius of a core point joins cluster ${latest.cluster + 1}.`;
  }

  const neighbourRank = Math.max(1, state.minPoints - 1);
  const distances = kDistances(data, neighbourRank);
  const probeCount = data.filter((p) => Math.hypot(p.x - state.probe.x, p.y - state.probe.y) <= state.eps).length;

  let message: PlaygroundMessage | null = null;
  if (data.length > 0 && run.clusters === 0) {
    message = {
      tone: 'info',
      text: `No point has ${state.minPoints} points within its radius, so everything is noise. Make the radius bigger, or ask for fewer points.`,
    };
  }

  return {
    points: [
      ...data.map((p, i): PlotPoint => {
        if (run.kinds[i] === 'noise') return isFinished ? { x: p.x, y: p.y, ...clusterLook(-1) } : { x: p.x, y: p.y, shape: 'circle' };
        if (!reached.has(i)) return { x: p.x, y: p.y, shape: 'circle' };
        return { x: p.x, y: p.y, ...clusterLook(run.labels[i]), ring: run.kinds[i] === 'border' };
      }),
      { x: state.probe.x, y: state.probe.y, shape: 'diamond' },
    ],
    probeIndex: data.length,
    xDomain,
    yDomain,
    step,
    lastStep,
    stepText,
    clusters: run.clusters,
    sizes: Array.from({ length: run.clusters }, (_, cluster) => run.labels.filter((label) => label === cluster).length),
    coreCount: count('core'),
    borderCount: count('border'),
    noiseCount,
    probeCircle: Array.from({ length: CIRCLE_CORNERS + 1 }, (_, i) => {
      const angle = (2 * Math.PI * (i % CIRCLE_CORNERS)) / CIRCLE_CORNERS;
      return { x: state.probe.x + state.eps * Math.cos(angle), y: state.probe.y + state.eps * Math.sin(angle) };
    }),
    probeCount,
    probeIsDense: probeCount + 1 >= state.minPoints,
    distanceCurve: distances.map((y, i) => ({ x: i + 1, y })),
    neighbourRank,
    epsLine: [{ x: 1, y: state.eps }, { x: Math.max(2, distances.length), y: state.eps }],
    distanceTop: Math.max(state.eps, ...distances, 0.1) * 1.1,
    message,
  };
}
