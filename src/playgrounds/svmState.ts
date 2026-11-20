// State and drawing data for the support vector machine lesson.
// Part 1: a border with its "street" (the margin), the support vectors, and the settings C and gamma.
// Part 2: the lifting picture, which shows how a ring becomes separable by a flat plane when a third number is added.

import { clamp, clipImplicitLine, type Domain } from '../components/plot/geometry';
import type { PlaygroundMessage } from '../components/plot/PlaygroundFrame';
import type { PlotHeatmap, PlotPoint } from '../components/plot/Plot2D';
import { CLASS_DATASETS, classCount, regionGrid } from '../ml/classData';
import type { Point } from '../ml/linearRegression';
import { fitSvm, type Kernel } from '../ml/svm';
import { INITIAL_DATA, classesOf, domainsOf, pointsOf, reduceData, type DataAction, type DataState } from './classDataState';

const CLASS_SHAPES = ['circle', 'square', 'triangle', 'diamond'] as const;

// ---------- Part 1: the border and its street ----------

/** The sliders work in powers of ten: -2 means 0.01 and 2 means 100. */
export const LOG_C_RANGE: Domain = [-2, 2];
export const LOG_GAMMA_RANGE: Domain = [-2, 1];
/** The solver compares every point with every other point, so the number of points is kept small. */
export const POINT_CAP = 80;

export type State = { data: DataState; kernel: Kernel; logC: number; logGamma: number };
export type Action =
  | { type: 'reset' }
  | { type: 'data'; action: DataAction }
  | { type: 'setKernel'; kernel: Kernel }
  | { type: 'setLogC'; logC: number }
  | { type: 'setLogGamma'; logGamma: number };

export const INITIAL: State = { data: INITIAL_DATA, kernel: 'linear', logC: 0, logGamma: 0 };

const within = (value: number, range: Domain, fallback: number) => (Number.isFinite(value) ? clamp(value, range) : fallback);

export function reduce(state: State, action: Action): State {
  switch (action.type) {
    case 'reset':
      return INITIAL;
    case 'data':
      return { ...state, data: reduceData(state.data, action.action, POINT_CAP) };
    case 'setKernel':
      return { ...state, kernel: action.kernel === 'rbf' ? 'rbf' : 'linear' };
    case 'setLogC':
      return { ...state, logC: within(action.logC, LOG_C_RANGE, state.logC) };
    case 'setLogGamma':
      return { ...state, logGamma: within(action.logGamma, LOG_GAMMA_RANGE, state.logGamma) };
  }
}

type Segment = [Point, Point] | null;

export type View = {
  /** the data points; a support vector carries a ring */
  points: PlotPoint[];
  xDomain: Domain;
  yDomain: Domain;
  C: number;
  gamma: number;
  /** the side that the model chooses for every small cell of the graph */
  regions: PlotHeatmap | null;
  /** linear kernel: the border, and the two edges of the street on its sides */
  boundary: Segment;
  margins: [Segment, Segment];
  /** linear kernel: the width of the street; null when there is none to show */
  margin: number | null;
  /** linear kernel: true when the street is wider than the whole graph, so the model separates nothing */
  isTooWide: boolean;
  /** true for an uploaded file: its inputs were scaled before fitting, and the width of the street is in scaled units */
  isScaled: boolean;
  supportCount: number;
  accuracy: number | null;
  message: PlaygroundMessage | null;
};

export function view(state: State): View {
  const data = pointsOf(state.data);
  const { xDomain, yDomain } = domainsOf(state.data);
  const C = 10 ** state.logC;
  const gamma = 10 ** state.logGamma;
  const marks = (rings: Set<number>): PlotPoint[] => data.map((p, i) => ({ x: p.x, y: p.y, series: p.label, shape: CLASS_SHAPES[p.label], ring: rings.has(i) }));
  const common = { xDomain, yDomain, C, gamma };

  // The numbers of an uploaded file can be of any size (an age next to a salary). An SVM works with distances, so such
  // inputs are first scaled to mean 0 and spread 1, as the lesson advises. The built-in data is used as it is.
  const isScaled = state.data.csv !== null;
  const mean = (values: number[]) => values.reduce((sum, v) => sum + v, 0) / Math.max(1, values.length);
  const spreadOf = (values: number[]) => Math.sqrt(mean(values.map((v) => (v - mean(values)) ** 2))) || 1;
  const centre = isScaled ? { x: mean(data.map((p) => p.x)), y: mean(data.map((p) => p.y)) } : { x: 0, y: 0 };
  const spread = isScaled ? { x: spreadOf(data.map((p) => p.x)), y: spreadOf(data.map((p) => p.y)) } : { x: 1, y: 1 };
  const scaled = (p: Point): Point => ({ x: (p.x - centre.x) / spread.x, y: (p.y - centre.y) / spread.y });

  const fitted = classCount(data) < 2 ? null : fitSvm(data.map((p) => ({ ...scaled(p), label: p.label })), state.kernel, C, gamma);
  // the same model, asked with points in the units of the graph
  const model = fitted && { ...fitted, decision: (p: Point) => fitted.decision(scaled(p)), predict: (p: Point) => fitted.predict(scaled(p)) };
  if (!model) {
    return {
      ...common,
      points: marks(new Set()),
      regions: null,
      boundary: null,
      margins: [null, null],
      margin: null,
      isTooWide: false,
      isScaled: false,
      supportCount: 0,
      accuracy: null,
      message: { tone: 'info', text: 'The model needs examples of at least two groups.' },
    };
  }

  // the three lines of a linear model: decision value 0 (the border), +1 and -1 (the edges of the street)
  // (w and b are for the scaled inputs; dividing by the spreads writes the same line for the units of the graph)
  const lineAt = (value: number): Segment => {
    if (!model.w || model.margin === null) return null;
    const wx = model.w[0] / spread.x;
    const wy = model.w[1] / spread.y;
    return clipImplicitLine(wx, wy, model.b - wx * centre.x - wy * centre.y - value, xDomain, yDomain);
  };

  const graphSize = Math.hypot((xDomain[1] - xDomain[0]) / spread.x, (yDomain[1] - yDomain[0]) / spread.y);
  const isTooWide = model.margin !== null && model.margin > graphSize;

  const groups = classesOf(state.data);
  let message: PlaygroundMessage | null = null;
  if (groups > 2 && state.data.csv) {
    message = {
      tone: 'info',
      text: `This file has ${groups} groups. A support vector machine separates two sides: here "${state.data.csv.classNames[1]}" against all the others.`,
    };
  } else if (!model.converged) {
    message = { tone: 'info', text: 'The search was stopped before it had finished. The picture shows the best border found so far.' };
  }

  return {
    ...common,
    points: marks(new Set(model.supportVectors)),
    regions: { kind: 'classes', values: regionGrid(model.predict, xDomain, yDomain) },
    boundary: lineAt(0),
    margins: [lineAt(1), lineAt(-1)],
    margin: isTooWide ? null : model.margin,
    isTooWide,
    isScaled,
    supportCount: model.supportVectors.length,
    accuracy: data.filter((p) => model.predict(p) === (p.label === 1 ? 1 : 0)).length / data.length,
    message,
  };
}

// ---------- Part 2: lifting the ring ----------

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
export type LiftState = { height: number };
export type LiftAction = { type: 'reset' } | { type: 'setHeight'; height: number };
export const LIFT_INITIAL: LiftState = { height: 1 };

export function reduceLift(state: LiftState, action: LiftAction): LiftState {
  if (action.type === 'reset') return LIFT_INITIAL;
  return Number.isFinite(action.height) ? { height: clamp(action.height, LIFT_RANGE) } : state;
}

export type LiftView = {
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

export function liftView(state: LiftState): LiftView {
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
