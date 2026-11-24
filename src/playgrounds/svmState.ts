// State and drawing data for the support vector machine lesson, part 1: a border with its "street" (the margin), the support
// vectors, and the settings C and gamma. Part 2 (lifting the ring) is in liftState.ts.

import { clampOr, clipImplicitLine, type Domain } from '../components/plot/geometry';
import type { PlaygroundMessage } from '../components/plot/PlaygroundFrame';
import type { PlotHeatmap, PlotPoint } from '../components/plot/Plot2D';
import { classCount, regionGrid } from '../ml/classData';
import type { Point } from '../ml/linearRegression';
import { standardizeInputs } from '../ml/scaling';
import { fitSvm, type Kernel, type SvmModel } from '../ml/svm';
import { CLASS_SHAPES, INITIAL_DATA, classesOf, domainsOf, pointsOf, reduceData, type DataAction, type DataState } from './classDataState';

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

export function reduce(state: State, action: Action): State {
  switch (action.type) {
    case 'reset':
      return INITIAL;
    case 'data':
      return { ...state, data: reduceData(state.data, action.action, POINT_CAP) };
    case 'setKernel':
      return { ...state, kernel: action.kernel === 'rbf' ? 'rbf' : 'linear' };
    case 'setLogC':
      return { ...state, logC: clampOr(action.logC, LOG_C_RANGE, state.logC) };
    case 'setLogGamma':
      return { ...state, logGamma: clampOr(action.logGamma, LOG_GAMMA_RANGE, state.logGamma) };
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

/** The fitted machine and the scaling of its inputs: the heavy part of the view. The class of the next clicked point does not change it. */
export type Model = {
  /** null without examples of two groups; it works on the scaled inputs */
  fitted: SvmModel | null;
  /** the inputs are moved by `centre` and divided by `spread` before fitting (an uploaded file only) */
  centre: Point;
  spread: Point;
};

const scaledIn = ({ centre, spread }: Model, p: Point): Point => ({ x: (p.x - centre.x) / spread.x, y: (p.y - centre.y) / spread.y });

export function computeModel(state: State): Model {
  const data = pointsOf(state.data);
  // The numbers of an uploaded file can be of any size (an age next to a salary). An SVM works with distances, so such
  // inputs are first scaled to mean 0 and spread 1, as the lesson advises. The built-in data is used as it is.
  const inputs = state.data.csv !== null ? standardizeInputs(data) : null;
  const centre = inputs ? { x: inputs.centre[0], y: inputs.centre[1] } : { x: 0, y: 0 };
  const spread = inputs ? { x: inputs.spread[0] || 1, y: inputs.spread[1] || 1 } : { x: 1, y: 1 }; // an input with no spread is only moved
  const scaling: Model = { fitted: null, centre, spread };
  if (classCount(data) < 2) return scaling;
  return { ...scaling, fitted: fitSvm(data.map((p) => ({ ...scaledIn(scaling, p), label: p.label })), state.kernel, 10 ** state.logC, 10 ** state.logGamma) };
}

export function view(state: State, model: Model = computeModel(state)): View {
  const data = pointsOf(state.data);
  const { xDomain, yDomain } = domainsOf(state.data);
  const marks = (rings: Set<number>): PlotPoint[] => data.map((p, i) => ({ x: p.x, y: p.y, series: p.label, shape: CLASS_SHAPES[p.label], ring: rings.has(i) }));
  const common = { xDomain, yDomain, C: 10 ** state.logC, gamma: 10 ** state.logGamma };
  const { fitted, spread } = model;
  if (!fitted) {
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

  // the same model, asked with points in the units of the graph
  const predict = (p: Point) => fitted.predict(scaledIn(model, p));
  const lineAt = (value: number) => lineOf(fitted, model, value, xDomain, yDomain);
  const graphSize = Math.hypot((xDomain[1] - xDomain[0]) / spread.x, (yDomain[1] - yDomain[0]) / spread.y);
  const isTooWide = fitted.margin !== null && fitted.margin > graphSize;

  return {
    ...common,
    points: marks(new Set(fitted.supportVectors)),
    regions: { kind: 'classes', values: regionGrid(predict, xDomain, yDomain) },
    boundary: lineAt(0),
    margins: [lineAt(1), lineAt(-1)],
    margin: isTooWide ? null : fitted.margin,
    isTooWide,
    isScaled: state.data.csv !== null,
    supportCount: fitted.supportVectors.length,
    accuracy: data.filter((p) => predict(p) === (p.label === 1 ? 1 : 0)).length / data.length,
    message: messageFor(state, fitted),
  };
}

/**
 * One of the three lines of a linear model: decision value 0 (the border), +1 and -1 (the edges of the street).
 * w and b are for the scaled inputs; dividing by the spreads writes the same line for the units of the graph.
 */
function lineOf(fitted: SvmModel, { centre, spread }: Model, value: number, xDomain: Domain, yDomain: Domain): Segment {
  if (!fitted.w || fitted.margin === null) return null;
  const wx = fitted.w[0] / spread.x;
  const wy = fitted.w[1] / spread.y;
  return clipImplicitLine(wx, wy, fitted.b - wx * centre.x - wy * centre.y - value, xDomain, yDomain);
}

function messageFor(state: State, fitted: SvmModel): PlaygroundMessage | null {
  const groups = classesOf(state.data);
  if (groups > 2 && state.data.csv) {
    return {
      tone: 'info',
      text: `This file has ${groups} groups. A support vector machine separates two sides: here "${state.data.csv.classNames[1]}" against all the others.`,
    };
  }
  if (!fitted.converged) return { tone: 'info', text: 'The search was stopped before it had finished. The picture shows the best border found so far.' };
  return null;
}
