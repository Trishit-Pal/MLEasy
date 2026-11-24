// State and drawing data for the support vector machine lesson, part 2: the lifting picture, which shows how a ring
// becomes separable by a flat plane when a third number is added.

import { clamp, type Domain } from '../components/plot/geometry';
import type { PlotPoint } from '../components/plot/Plot2D';
import { CLASS_DATASETS } from '../ml/classData';
import type { Point } from '../ml/linearRegression';
import { CLASS_SHAPES } from './classDataState';

const RING = CLASS_DATASETS.circles.points;
const RING_CENTRE: Point = {
  x: RING.reduce((sum, p) => sum + p.x, 0) / RING.length,
  y: RING.reduce((sum, p) => sum + p.y, 0) / RING.length,
};
/** The third number of a point: its squared distance from the centre of the data. */
const lifted = (p: Point) => (p.x - RING_CENTRE.x) ** 2 + (p.y - RING_CENTRE.y) ** 2;
const HEIGHTS = RING.map(lifted);
const meanHeight = (label: number) => {
  const own = HEIGHTS.filter((_, i) => RING[i].label === label);
  return own.reduce((sum, v) => sum + v, 0) / own.length;
};
/** The group in the middle of the ring: the one whose points are lifted the least. */
const INNER_LABEL = meanHeight(0) < meanHeight(1) ? 0 : 1;
const CIRCLE_POINTS = 73;

export const LIFT_RANGE: Domain = [0, 25];
export type State = { height: number };
export type Action = { type: 'reset' } | { type: 'setHeight'; height: number };
export const INITIAL: State = { height: 1 };

export function reduce(state: State, action: Action): State {
  if (action.type === 'reset') return INITIAL;
  return Number.isFinite(action.height) ? { height: clamp(action.height, LIFT_RANGE) } : state;
}

export type View = {
  centre: Point;
  /** every data point with its third number as the height */
  points: { x: number; y: number; z: number }[];
  /** the same points for the flat graph */
  flatPoints: PlotPoint[];
  /** the flat plane at the chosen height */
  plane: { x: number[]; y: number[]; z: number[][] };
  /** on the flat graph, the plane is this circle around the centre */
  radius: number;
  circle: Point[];
  /** the highest point of the inner group and the lowest point of the ring: a plane between them separates the groups */
  innerTop: number;
  outerBottom: number;
  /** the share of the points on the right side of the plane (inner group below, ring above) */
  accuracy: number;
};

export function view(state: State): View {
  const radius = Math.sqrt(state.height);
  const right = RING.filter((p, i) => HEIGHTS[i] < state.height === (p.label === INNER_LABEL)).length;
  return {
    centre: RING_CENTRE,
    points: RING.map((p, i) => ({ x: p.x, y: p.y, z: HEIGHTS[i] })),
    flatPoints: RING.map((p) => ({ x: p.x, y: p.y, series: p.label, shape: CLASS_SHAPES[p.label] })),
    plane: { x: [0, 10], y: [0, 10], z: [[state.height, state.height], [state.height, state.height]] },
    radius,
    circle: Array.from({ length: CIRCLE_POINTS }, (_, i) => {
      const angle = (2 * Math.PI * i) / (CIRCLE_POINTS - 1);
      return { x: RING_CENTRE.x + radius * Math.cos(angle), y: RING_CENTRE.y + radius * Math.sin(angle) };
    }),
    innerTop: Math.max(...HEIGHTS.filter((_, i) => RING[i].label === INNER_LABEL)),
    outerBottom: Math.min(...HEIGHTS.filter((_, i) => RING[i].label !== INNER_LABEL)),
    accuracy: right / RING.length,
  };
}
