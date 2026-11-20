// State and drawing data for the polynomial regression playground:
// points, a curve of a chosen degree, its formula, and a prediction for a new input.

import { plainNumber, short } from '../components/plot/format';
import { clamp, paddedDomain, type Domain } from '../components/plot/geometry';
import type { PlaygroundMessage } from '../components/plot/PlaygroundFrame';
import type { PlotPoint } from '../components/plot/Plot2D';
import braking from '../data/datasets/braking.json';
import wavy from '../data/datasets/wavy.json';
import { HOURS_SCORE } from '../ml/datasets';
import type { Point } from '../ml/linearRegression';
import { plainCoefficients, polyFit, polyLoss, polyPredict } from '../ml/polynomial';

export const MAX_DEGREE = 10;
export const MAX_ADDED = 60;
const MAX_FORMULA_DEGREE = 3;
const CURVE_POINTS = 160;

export type DataId = 'braking' | 'wave' | 'line' | 'own';
type DataSet = { label: string; points: Point[]; xLabel: string; yLabel: string; xDomain: Domain; yDomain: Domain };

export const DATA: Record<DataId, DataSet> = {
  braking: { label: 'Stopping distance of a car', points: braking, xLabel: 'speed (km/h)', yLabel: 'distance to stop (m)', xDomain: [0, 140], yDomain: [0, 160] },
  wave: { label: 'A wave', points: wavy, xLabel: 'x', yLabel: 'y', xDomain: [0, 6], yDomain: [-5, 45] },
  line: { label: 'Hours studied and exam score', points: HOURS_SCORE, xLabel: 'hours studied', yLabel: 'exam score', xDomain: [0, 6], yDomain: [0, 60] },
  own: { label: 'My own points (start empty)', points: [], xLabel: 'x', yLabel: 'y', xDomain: [0, 10], yDomain: [0, 10] },
};

export type CsvPoints = { points: Point[]; xName: string; yName: string };

export type State = {
  dataId: DataId;
  csv: CsvPoints | null;
  degree: number;
  /** points the learner clicked in */
  added: Point[];
  /** new places of dragged built-in (or uploaded) points, by index */
  moved: Record<number, Point>;
  /** the new input that the model is asked about */
  probeX: number;
};

export type Action =
  | { type: 'reset' }
  | { type: 'setData'; dataId: DataId }
  | { type: 'setCsv'; csv: CsvPoints | null }
  | { type: 'setDegree'; degree: number }
  | { type: 'addPoint'; p: Point }
  | { type: 'movePoint'; index: number; p: Point }
  | { type: 'setProbe'; x: number };

/** The axes and labels for the current data. An uploaded file gets axes that fit its numbers, with room to the sides. */
function frame(state: Pick<State, 'dataId' | 'csv'>): Omit<DataSet, 'label'> {
  if (!state.csv) return DATA[state.dataId];
  const { points, xName, yName } = state.csv;
  return { points, xLabel: xName, yLabel: yName, xDomain: paddedDomain(points.map((p) => p.x), 0.2), yDomain: paddedDomain(points.map((p) => p.y), 0.3) };
}

const middle = ([low, high]: Domain) => (low + high) / 2;

function withData(state: State, data: Pick<State, 'dataId' | 'csv'>): State {
  return { ...state, ...data, added: [], moved: {}, probeX: middle(frame(data).xDomain) };
}

export const INITIAL: State = withData({ dataId: 'braking', csv: null, degree: 2, added: [], moved: {}, probeX: 0 }, { dataId: 'braking', csv: null });

export function reduce(state: State, action: Action): State {
  const { xDomain, yDomain, points: base } = frame(state);
  const onGraph = (p: Point): Point => ({ x: clamp(p.x, xDomain), y: clamp(p.y, yDomain) });

  switch (action.type) {
    case 'reset':
      return INITIAL;
    case 'setData':
      return withData(state, { dataId: action.dataId, csv: null });
    case 'setCsv':
      return withData(state, { dataId: state.dataId, csv: action.csv });
    case 'setDegree':
      return { ...state, degree: Number.isFinite(action.degree) ? Math.min(MAX_DEGREE, Math.max(1, Math.round(action.degree))) : state.degree };
    case 'addPoint':
      return state.added.length >= MAX_ADDED ? state : { ...state, added: [...state.added, onGraph(action.p)] };
    case 'movePoint': {
      const addedIndex = action.index - base.length;
      if (!Number.isInteger(action.index) || action.index < 0 || addedIndex >= state.added.length) return state;
      if (addedIndex < 0) return { ...state, moved: { ...state.moved, [action.index]: onGraph(action.p) } };
      return { ...state, added: state.added.map((p, i) => (i === addedIndex ? onGraph(action.p) : p)) };
    }
    case 'setProbe':
      return { ...state, probeX: Number.isFinite(action.x) ? clamp(action.x, xDomain) : state.probeX };
  }
}

export type View = {
  points: PlotPoint[];
  /** the fitted curve, as points from the left edge of the graph to the right edge; empty when nothing can be fitted */
  curve: Point[];
  /** the straight-line fit of the same points, for comparison (null when the curve itself is the line, or there is none) */
  line: { w: number; b: number } | null;
  /** the degree really used (cut down when there are too few points) */
  usedDegree: number;
  loss: number | null;
  lineLoss: number | null;
  /** the curve written out, for degrees 1 to 3 */
  formula: string | null;
  /** the model's answer for the new input */
  prediction: number | null;
  /** true when the new input lies left or right of all the points */
  isOutsideData: boolean;
  message: PlaygroundMessage | null;
  xDomain: Domain;
  yDomain: Domain;
  xLabel: string;
  yLabel: string;
};

const POWER_MARKS = ['', '·x', '·x²', '·x³'];

/** One number of the formula, without its sign: three digits, or written out in full when it is very small. */
function size(value: number): string {
  const positive = Math.abs(value);
  return positive >= 0.01 || positive === 0 ? short(positive) : plainNumber(positive);
}

/** Anything this many times smaller than the biggest number of the formula is rounding noise of the computer, and is shown as 0. */
const NOISE = 1e-9;

function formulaOf(found: number[]): string {
  const biggest = Math.max(1, ...found.map(Math.abs));
  const coefficients = found.map((c) => (Math.abs(c) < NOISE * biggest ? 0 : c));
  const terms = coefficients.map((c, power) => {
    const sign = power === 0 ? (c < 0 ? '−' : '') : c < 0 ? ' − ' : ' + ';
    return `${sign}${size(c)}${POWER_MARKS[power]}`;
  });
  return `y = ${terms.join('')}`;
}

export function view(state: State): View {
  const { points: base, xDomain, yDomain, xLabel, yLabel } = frame(state);
  const all: Point[] = [...base.map((p, i) => state.moved[i] ?? p), ...state.added];
  const points: PlotPoint[] = all.map((p, i) => (i < base.length ? { ...p } : { ...p, kind: 'added' as const }));
  const common = { points, xDomain, yDomain, xLabel, yLabel };
  const nothing = { curve: [], line: null, usedDegree: 0, loss: null, lineLoss: null, formula: null, prediction: null, isOutsideData: false };

  const model = polyFit(all, state.degree);
  if (!model) {
    return { ...common, ...nothing, message: { tone: 'info', text: 'Click on the graph to add points. The curve appears when there are at least two.' } };
  }

  const hasOneX = model.xMin === model.xMax;
  let message: PlaygroundMessage | null = null;
  if (all.length === 1) message = { tone: 'info', text: 'One point is not enough for a curve. Add more points.' };
  else if (hasOneX) message = { tone: 'info', text: 'All the points have the same x, so only a flat line can be fitted. Add a point further left or right.' };
  else if (model.degree < state.degree) {
    message = { tone: 'info', text: `With ${model.degree + 1} different x values the degree cannot be higher than ${model.degree}, so degree ${model.degree} is used.` };
  }

  // keep the curve's numbers sane: a wild curve is cut just outside the graph, where it is not drawn anyway
  const span = yDomain[1] - yDomain[0];
  const drawable: Domain = [yDomain[0] - span, yDomain[1] + span];
  const curve = Array.from({ length: CURVE_POINTS }, (_, i) => {
    const x = xDomain[0] + ((xDomain[1] - xDomain[0]) * i) / (CURVE_POINTS - 1);
    return { x, y: clamp(polyPredict(model, x), drawable) };
  });

  const lineModel = hasOneX ? null : polyFit(all, 1)!;
  const [b, w] = lineModel ? plainCoefficients(lineModel) : [0, 0];
  return {
    ...common,
    curve,
    line: lineModel && model.degree > 1 ? { w, b } : null,
    usedDegree: model.degree,
    loss: polyLoss(model, all),
    lineLoss: lineModel ? polyLoss(lineModel, all) : null,
    // a degree of 0 (one point, or one x value only) is a flat line: its formula is just its height
    formula: model.degree <= MAX_FORMULA_DEGREE ? formulaOf(plainCoefficients(model)) : null,
    prediction: polyPredict(model, state.probeX),
    isOutsideData: state.probeX < model.xMin || state.probeX > model.xMax,
    message,
  };
}

const SPACE_GRID = 13;
/** The second input is drawn as x² ÷ 100, so that its axis labels are numbers of the same size as on the other two axes (0 to 144, not 0 to 14,400). */
export const SQUARE_UNIT = 100;
const SPACE_MAX_SPEED = 120;

/**
 * The stopping-distance data seen with two inputs instead of one: the speed and the speed squared.
 * In that space the degree 2 model is a flat plane, and the curve of the 2D graph is the line where
 * the plane passes over the path (x, x²). A degree 1 model is a plane too, but one that cannot tilt
 * along the second input.
 */
export function featureSpace(degree: 1 | 2 = 2) {
  const model = polyFit(braking, degree)!;
  const [a0, a1, a2 = 0] = plainCoefficients(model);
  const steps = Array.from({ length: SPACE_GRID }, (_, i) => i / (SPACE_GRID - 1));
  const x = steps.map((t) => t * SPACE_MAX_SPEED);
  const y = steps.map((t) => (t * SPACE_MAX_SPEED ** 2) / SQUARE_UNIT);
  const curveX = Array.from({ length: 61 }, (_, i) => (i / 60) * SPACE_MAX_SPEED);
  return {
    x,
    y,
    z: y.map((second) => x.map((first) => a0 + a1 * first + a2 * SQUARE_UNIT * second)),
    points: braking.map((p) => ({ x: p.x, y: p.x ** 2 / SQUARE_UNIT, z: p.y })),
    curve: { x: curveX, y: curveX.map((value) => value ** 2 / SQUARE_UNIT), z: curveX.map((value) => polyPredict(model, value)) },
  };
}
