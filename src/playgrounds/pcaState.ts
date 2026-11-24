// State and drawing data for the PCA lesson, part 1: two inputs. A line through the mean can be turned; the page shows how
// much spread it keeps. Part 2 (three inputs close to a flat sheet) is in cloudState.ts.

import { clamp, type Domain } from '../components/plot/geometry';
import type { PlaygroundMessage } from '../components/plot/PlaygroundFrame';
import type { PlotArrow, PlotPath, PlotPoint } from '../components/plot/Plot2D';
import type { Point } from '../ml/linearRegression';
import { pca } from '../ml/pca';
import { INITIAL_CLUSTER_DATA, clusterDomainsOf, clusterPointsOf, reduceClusterData, type ClusterDataAction, type ClusterDataState } from './clusterDataState';

export const ANGLE_RANGE: Domain = [0, 180];
export const POINT_CAP = 200;
const CURVE_STEP = 2;
/** Long enough to cross the whole graph from any place inside it. */
const LINE_REACH = 20;

export type State = {
  data: ClusterDataState;
  /** the direction of the line in degrees: 0 = level, 90 = upright */
  angle: number;
};

export type Action = { type: 'reset' } | { type: 'data'; action: ClusterDataAction } | { type: 'setAngle'; angle: number } | { type: 'snapToBest' };

export const INITIAL: State = { data: { ...INITIAL_CLUSTER_DATA, dataset: 'stretched' }, angle: 0 };

type Facts = { mean: Point; components: Point[]; variances: number[]; ratios: number[]; bestAngle: number };

function factsOf(points: Point[]): Facts {
  const model = pca(points.map((p) => [p.x, p.y]));
  const components = [0, 1].map((i) => ({ x: model.components[i]?.[0] ?? (i === 0 ? 1 : 0), y: model.components[i]?.[1] ?? (i === 0 ? 0 : 1) }));
  const degrees = (Math.atan2(components[0].y, components[0].x) * 180) / Math.PI;
  return {
    mean: { x: model.mean[0] ?? 0, y: model.mean[1] ?? 0 },
    components,
    variances: [model.variances[0] ?? 0, model.variances[1] ?? 0],
    ratios: [model.ratios[0] ?? 0, model.ratios[1] ?? 0],
    bestAngle: ((degrees % 180) + 180) % 180, // a line has no front and back: 200 degrees is the same line as 20
  };
}

export function reduce(state: State, action: Action): State {
  switch (action.type) {
    case 'reset':
      return INITIAL;
    case 'data':
      return { ...state, data: reduceClusterData(state.data, action.action, POINT_CAP) };
    case 'setAngle':
      return { ...state, angle: Number.isFinite(action.angle) ? Math.round(clamp(action.angle, ANGLE_RANGE)) : state.angle };
    case 'snapToBest':
      return { ...state, angle: Math.round(factsOf(clusterPointsOf(state.data)).bestAngle) };
  }
}

export type View = {
  /** the data points, then the mean as a diamond */
  points: PlotPoint[];
  dataCount: number;
  xDomain: Domain;
  yDomain: Domain;
  /** the line through the mean, as two far ends */
  line: [Point, Point];
  /** from every point straight to the line */
  droplines: PlotPath[];
  /** the two directions that PCA finds, each as long as one spread along it */
  arrows: PlotArrow[];
  /** the spread (variance) along the line, the spread away from it, and their sum */
  kept: number;
  lost: number;
  total: number;
  keptShare: number;
  bestAngle: number;
  bestShare: number;
  /** the share kept for every angle from 0 to 180 */
  curve: Point[];
  curveHead: number;
  message: PlaygroundMessage | null;
};

/** The spread of the points along a direction given in degrees. */
function spreadAlong(points: Point[], mean: Point, angle: number): number {
  if (points.length < 2) return 0;
  const radians = (angle * Math.PI) / 180;
  const sum = points.reduce((total, p) => total + ((p.x - mean.x) * Math.cos(radians) + (p.y - mean.y) * Math.sin(radians)) ** 2, 0);
  return sum / (points.length - 1);
}

export function view(state: State): View {
  const data = clusterPointsOf(state.data);
  const { xDomain, yDomain } = clusterDomainsOf(state.data);
  const facts = factsOf(data);
  const { mean } = facts;
  const total = facts.variances[0] + facts.variances[1];
  const radians = (state.angle * Math.PI) / 180;
  const along = { x: Math.cos(radians), y: Math.sin(radians) };
  const kept = spreadAlong(data, mean, state.angle);
  const share = (value: number) => (total > 0 ? value / total : 0);

  const angles = Array.from({ length: Math.floor(180 / CURVE_STEP) + 1 }, (_, i) => i * CURVE_STEP);
  return {
    points: [...data.map((p): PlotPoint => ({ x: p.x, y: p.y })), { x: mean.x, y: mean.y, shape: 'diamond', ring: true }],
    dataCount: data.length,
    xDomain,
    yDomain,
    line: [
      { x: mean.x - LINE_REACH * along.x, y: mean.y - LINE_REACH * along.y },
      { x: mean.x + LINE_REACH * along.x, y: mean.y + LINE_REACH * along.y },
    ],
    droplines: data.map((p, i) => {
      const distance = (p.x - mean.x) * along.x + (p.y - mean.y) * along.y;
      const foot = { x: mean.x + distance * along.x, y: mean.y + distance * along.y };
      return { id: `drop-${i}`, points: [p, foot], series: 4, thin: true, label: i === 0 ? 'From every point straight to the line: the part that is lost' : '' };
    }),
    arrows: facts.components.map((component, i) => ({
      id: `direction-${i}`,
      from: mean,
      to: { x: mean.x + Math.sqrt(facts.variances[i]) * component.x, y: mean.y + Math.sqrt(facts.variances[i]) * component.y },
      series: i === 0 ? 1 : 2,
      label: total > 0 ? (i === 0 ? '1st' : '2nd') : undefined,
    })),
    kept,
    lost: Math.max(0, total - kept),
    total,
    keptShare: share(kept),
    bestAngle: facts.bestAngle,
    bestShare: facts.ratios[0],
    curve: angles.map((angle) => ({ x: angle, y: share(spreadAlong(data, mean, angle)) })),
    curveHead: Math.round(state.angle / CURVE_STEP),
    message: total > 0 ? null : { tone: 'info', text: 'There is no spread in this data (one point, or all points at the same place), so there is no direction to find.' },
  };
}
