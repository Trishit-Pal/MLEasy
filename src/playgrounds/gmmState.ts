// State and drawing data for the Gaussian mixture lesson: the E and M steps played back,
// the bells as ellipses, the shares of a movable point, and the mixture as hills in 3D.

import { clamp, type Domain } from '../components/plot/geometry';
import type { PlaygroundMessage } from '../components/plot/PlaygroundFrame';
import type { PlotHeatmap, PlotPath, PlotPoint } from '../components/plot/Plot2D';
import { regionGrid } from '../ml/classData';
import { clusterLook } from '../ml/clusterData';
import { MAX_GMM_ROUNDS, ellipseOf, mixtureDensity, responsibilitiesOf, runGmm, type GmmStep } from '../ml/gmm';
import { nearestCentre, runKMeans } from '../ml/kmeans';
import type { Point } from '../ml/linearRegression';
import { INITIAL_CLUSTER_DATA, clusterDomainsOf, clusterPointsOf, reduceClusterData, type ClusterDataAction, type ClusterDataState } from './clusterDataState';

export const K_RANGE: Domain = [1, 5];
export const POINT_CAP = 200;
export const HILLS_GRID = 41;
/** A point whose biggest share is below this carries a ring: the model is not sure where it belongs. */
const SURE_SHARE = 0.9;
const SHOW_LAST = 9999;

export type RegionChoice = 'mixture' | 'kmeans' | 'none';

export type State = {
  data: ClusterDataState;
  /** the number of bells */
  k: number;
  seed: number;
  /** a movable place whose shares are shown */
  probe: Point;
  regions: RegionChoice;
  stepIndex: number;
};

export type Action =
  | { type: 'reset' }
  | { type: 'data'; action: ClusterDataAction }
  | { type: 'setK'; k: number }
  | { type: 'newStart' }
  | { type: 'moveProbe'; p: Point }
  | { type: 'setRegions'; regions: RegionChoice }
  | { type: 'setStepIndex'; i: number };

export const INITIAL: State = { data: { ...INITIAL_CLUSTER_DATA, dataset: 'stripes' }, k: 2, seed: 1, probe: { x: 4.7, y: 5.6 }, regions: 'mixture', stepIndex: SHOW_LAST };

export function reduce(state: State, action: Action): State {
  switch (action.type) {
    case 'reset':
      return INITIAL;
    case 'data':
      return { ...state, data: reduceClusterData(state.data, action.action, POINT_CAP), stepIndex: SHOW_LAST };
    case 'setK':
      return { ...state, k: Number.isFinite(action.k) ? Math.round(clamp(action.k, K_RANGE)) : state.k, stepIndex: SHOW_LAST };
    case 'newStart':
      return { ...state, seed: state.seed + 1, stepIndex: SHOW_LAST };
    case 'moveProbe': {
      if (!Number.isFinite(action.p.x) || !Number.isFinite(action.p.y)) return state;
      const { xDomain, yDomain } = clusterDomainsOf(state.data);
      return { ...state, probe: { x: clamp(action.p.x, xDomain), y: clamp(action.p.y, yDomain) } };
    }
    case 'setRegions':
      return { ...state, regions: action.regions === 'kmeans' || action.regions === 'none' ? action.regions : 'mixture' };
    case 'setStepIndex':
      return { ...state, stepIndex: Number.isFinite(action.i) ? Math.max(0, Math.round(action.i)) : state.stepIndex };
  }
}

/** Every step of EM for the current data, number of bells and start. */
export function computeRun(state: State): GmmStep[] {
  return runGmm(clusterPointsOf(state.data), state.k, { seed: state.seed });
}

/** The centres that k-means finds for the same data and the same number of groups, to compare the regions. */
export function computeKMeans(state: State): Point[] {
  const steps = runKMeans(clusterPointsOf(state.data), state.k, { init: 'plusplus', seed: state.seed });
  return steps.length > 0 ? steps[steps.length - 1].centres : [];
}

export type View = {
  /** the data points, then the probe */
  points: PlotPoint[];
  dataCount: number;
  probeIndex: number;
  xDomain: Domain;
  yDomain: Domain;
  /** two closed lines for every bell: 1 spread and 2 spreads from its middle */
  ellipses: PlotPath[];
  regions: PlotHeatmap | null;
  step: number;
  lastStep: number;
  phase: GmmStep['phase'];
  stepText: string;
  /** the share (weight) of every bell */
  shares: number[];
  /** the shares of the probe for the bells */
  probeShares: number[];
  unsureCount: number;
  logLikelihood: number;
  /** the log-likelihood after 0, 1, 2, … rounds */
  curve: Point[];
  curveHead: number;
  curveDomain: Domain;
  message: PlaygroundMessage | null;
};

const strongest = (shares: number[]) => shares.indexOf(Math.max(...shares));

export function view(state: State, steps: GmmStep[] = computeRun(state), kMeansCentres: Point[] = computeKMeans(state)): View {
  const data = clusterPointsOf(state.data);
  const { xDomain, yDomain } = clusterDomainsOf(state.data);
  const lastStep = Math.max(0, steps.length - 1);
  const step = Math.min(state.stepIndex, lastStep);
  const shown: GmmStep = steps[step] ?? { phase: 'start', weights: [], means: [], covariances: [], responsibilities: [], logLikelihood: 0 };
  const bells = shown.means.length;
  const rounds = steps.filter((s) => s.phase === 'M').length;

  let stepText = 'Start: round bells on points of the data, with equal shares.';
  if (step === lastStep && step > 0) stepText = rounds >= MAX_GMM_ROUNDS ? `Stopped after ${MAX_GMM_ROUNDS} rounds.` : 'Finished: another round would change almost nothing.';
  else if (shown.phase === 'E') stepText = 'E step: every point is shared out between the bells.';
  else if (shown.phase === 'M') stepText = 'M step: every bell is fitted to its share of the points.';

  const ellipses: PlotPath[] = shown.means.flatMap((mean, k) => [
    {
      id: `bell-${k}-1`,
      points: ellipseOf(mean, shown.covariances[k], 1),
      series: clusterLook(k).series ?? 0,
      label: k === 0 ? 'Each bell: the inner line is 1 spread from its middle, the outer line 2 spreads' : '',
    },
    { id: `bell-${k}-2`, points: ellipseOf(mean, shown.covariances[k], 2), series: clusterLook(k).series ?? 0, label: '', thin: true },
  ]);

  let regions: PlotHeatmap | null = null;
  if (bells > 0 && state.regions === 'mixture') regions = { kind: 'classes', values: regionGrid((p) => strongest(responsibilitiesOf(shown, p)), xDomain, yDomain) };
  if (kMeansCentres.length > 0 && state.regions === 'kmeans') regions = { kind: 'classes', values: regionGrid((p) => nearestCentre(p, kMeansCentres), xDomain, yDomain) };

  const curve = steps.filter((s) => s.phase !== 'E').map((s, round) => ({ x: round, y: s.logLikelihood }));
  const lowest = Math.min(0, ...curve.map((p) => p.y));
  const highest = Math.max(lowest + 0.1, ...curve.map((p) => p.y));
  const margin = (highest - lowest) * 0.08;

  return {
    points: [
      ...data.map((p, i): PlotPoint => {
        const row = shown.responsibilities[i];
        if (!row) return { x: p.x, y: p.y, shape: 'circle' };
        return { x: p.x, y: p.y, ...clusterLook(strongest(row)), ring: Math.max(...row) < SURE_SHARE };
      }),
      { x: state.probe.x, y: state.probe.y, shape: 'diamond' },
    ],
    dataCount: data.length,
    probeIndex: data.length,
    xDomain,
    yDomain,
    ellipses,
    regions,
    step,
    lastStep,
    phase: shown.phase,
    stepText,
    shares: shown.weights,
    probeShares: bells > 0 ? responsibilitiesOf(shown, state.probe) : [],
    unsureCount: shown.responsibilities.filter((row) => Math.max(...row) < SURE_SHARE).length,
    logLikelihood: shown.logLikelihood,
    curve,
    curveHead: Math.floor(step / 2),
    curveDomain: [lowest - margin, highest + margin],
    message: data.length < state.k ? { tone: 'info', text: `There are only ${data.length} points, so there cannot be ${state.k} bells.` } : null,
  };
}

/** The finished mixture as hills: its density over a grid of the floor (z[row][column], row = y). */
export function computeHills(steps: GmmStep[], domain: Domain = [0, 10]): { x: number[]; y: number[]; z: number[][] } {
  const along = Array.from({ length: HILLS_GRID }, (_, i) => domain[0] + ((domain[1] - domain[0]) * i) / (HILLS_GRID - 1));
  const end = steps[steps.length - 1];
  return { x: along, y: along, z: along.map((y) => along.map((x) => (end ? mixtureDensity(end, { x, y }) : 0))) };
}
