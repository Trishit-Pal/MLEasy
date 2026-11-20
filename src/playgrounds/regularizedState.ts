// State and drawing data for the ridge / lasso / elastic net lesson.
// Part 1: a degree 9 curve through 15 points, with a penalty on its nine weights.
// Part 2: two weights only, to show why lasso reaches exactly 0 (the diamond) and ridge does not (the circle).

import { clamp, paddedDomain, type Domain } from '../components/plot/geometry';
import type { PlaygroundMessage } from '../components/plot/PlaygroundFrame';
import type { PlotBar, PlotHeatmap } from '../components/plot/Plot2D';
import wavy from '../data/datasets/wavy.json';
import type { Point } from '../ml/linearRegression';
import { fitRegularized, polynomialTable, softThreshold, type Penalty } from '../ml/regularized';

// ---------- Part 1: the curve ----------

export const DEGREE = 9;
export const TRAIN: Point[] = wavy.slice(0, 15);
export const TEST: Point[] = wavy.slice(15);
export const X_DOMAIN: Domain = [0, 5];
export const Y_DOMAIN: Domain = [-5, 45];
/** The strength slider works in powers of ten: -4 means 0.0001 and 3 means 1000. */
export const LOG_ALPHA_RANGE: Domain = [-4, 3];
const MIX_RANGE: Domain = [0.1, 0.9];
const CURVE_POINTS = 201;
const BAR_WIDTH = 0.6;

export type State = {
  penalty: Penalty;
  logAlpha: number;
  /** elastic net: the share of the lasso part */
  mix: number;
  /** new places of dragged training points, by index */
  moved: Record<number, Point>;
};

export type Action =
  | { type: 'reset' }
  | { type: 'setPenalty'; penalty: Penalty }
  | { type: 'setLogAlpha'; logAlpha: number }
  | { type: 'setMix'; mix: number }
  | { type: 'movePoint'; index: number; p: Point };

export const INITIAL: State = { penalty: 'ridge', logAlpha: -2, mix: 0.5, moved: {} };

export function reduce(state: State, action: Action): State {
  switch (action.type) {
    case 'reset':
      return INITIAL;
    case 'setPenalty':
      return { ...state, penalty: action.penalty };
    case 'setLogAlpha':
      return { ...state, logAlpha: Number.isFinite(action.logAlpha) ? clamp(action.logAlpha, LOG_ALPHA_RANGE) : state.logAlpha };
    case 'setMix':
      return { ...state, mix: Number.isFinite(action.mix) ? clamp(action.mix, MIX_RANGE) : state.mix };
    case 'movePoint':
      if (!Number.isInteger(action.index) || action.index < 0 || action.index >= TRAIN.length) return state;
      return { ...state, moved: { ...state.moved, [action.index]: { x: clamp(action.p.x, X_DOMAIN), y: clamp(action.p.y, Y_DOMAIN) } } };
  }
}

export type View = {
  train: Point[];
  alpha: number;
  /** the curve with the chosen penalty, and the same curve without any penalty */
  curve: Point[];
  plainCurve: Point[];
  /** the nine weights (for the scaled columns x, x², ..., x⁹), with and without the penalty */
  weights: number[];
  plainWeights: number[];
  /** the length of all nine weights together: one number for "how big are the weights" */
  weightSize: number;
  plainWeightSize: number;
  /** how many of the nine weights are exactly 0 */
  zeroCount: number;
  bars: PlotBar[];
  barDomain: Domain;
  trainLoss: number;
  testLoss: number;
  plainTrainLoss: number;
  plainTestLoss: number;
  message: PlaygroundMessage | null;
};

const meanSquaredError = (predictions: number[], points: Point[]) => predictions.reduce((sum, value, i) => sum + (value - points[i].y) ** 2, 0) / points.length;

export function view(state: State): View {
  const train = TRAIN.map((p, i) => state.moved[i] ?? p);
  const inputs = train.map((p) => p.x);
  const range: [number, number] = [Math.min(...inputs), Math.max(...inputs)];
  const table = polynomialTable(inputs, DEGREE, range);
  const answers = train.map((p) => p.y);
  const alpha = 10 ** state.logAlpha;

  const plain = fitRegularized(table, answers, 'none', 0);
  const model = state.penalty === 'none' ? plain : fitRegularized(table, answers, state.penalty, alpha, state.mix);

  // keep the curves' numbers sane: a wild curve is cut just outside the graph, where it is not drawn anyway
  const span = Y_DOMAIN[1] - Y_DOMAIN[0];
  const drawable: Domain = [Y_DOMAIN[0] - span, Y_DOMAIN[1] + span];
  const curveInputs = Array.from({ length: CURVE_POINTS }, (_, i) => X_DOMAIN[0] + ((X_DOMAIN[1] - X_DOMAIN[0]) * i) / (CURVE_POINTS - 1));
  const curveTable = polynomialTable(curveInputs, DEGREE, range);
  const curveOf = (predict: (row: number[]) => number) => curveInputs.map((x, i) => ({ x, y: clamp(predict(curveTable[i]), drawable) }));

  const testTable = polynomialTable(TEST.map((p) => p.x), DEGREE, range);
  const testLossOf = (predict: (row: number[]) => number) => meanSquaredError(testTable.map(predict), TEST);

  const zeroCount = model.weights.filter((w) => w === 0).length;
  let message: PlaygroundMessage | null = null;
  if (range[0] === range[1]) {
    message = { tone: 'info', text: 'All the training points have the same x, so there is no curve to fit. Drag a point left or right.' };
  } else if (zeroCount === DEGREE && state.penalty !== 'none') {
    message = { tone: 'info', text: 'The penalty is so strong that every weight is 0. The model is now a flat line at the average of the answers.' };
  }

  return {
    train,
    alpha,
    curve: curveOf(model.predict),
    plainCurve: curveOf(plain.predict),
    weights: model.weights,
    plainWeights: plain.weights,
    weightSize: Math.hypot(...model.weights),
    plainWeightSize: Math.hypot(...plain.weights),
    zeroCount,
    bars: model.weights.map((height, k) => ({ x: k + 1, width: BAR_WIDTH, height, series: 0 })),
    barDomain: model.weights.every((w) => w === 0) ? [-1, 1] : paddedDomain([...model.weights, 0], 0.15),
    trainLoss: model.trainLoss,
    testLoss: testLossOf(model.predict),
    plainTrainLoss: plain.trainLoss,
    plainTestLoss: testLossOf(plain.predict),
    message,
  };
}

// ---------- Part 2: two weights, a circle and a diamond ----------

/** The lowest point of the loss, where the two weights would end without a penalty. */
export const SHAPE_BEST: Point = { x: 2, y: 0.6 };
export const SHAPE_ALPHA_RANGE: Domain = [0, 2.5];
export const SHAPE_X_DOMAIN: Domain = [-2.5, 3.5];
export const SHAPE_Y_DOMAIN: Domain = [-2.7, 3.3];
const CIRCLE_POINTS = 73;
const MAP_CELLS = 60;

export type ShapePenalty = 'ridge' | 'lasso';
export type ShapeState = { penalty: ShapePenalty; alpha: number };
export type ShapeAction = { type: 'reset' } | { type: 'setPenalty'; penalty: ShapePenalty } | { type: 'setAlpha'; alpha: number };

export const SHAPE_INITIAL: ShapeState = { penalty: 'lasso', alpha: 0.3 };

export function reduceShape(state: ShapeState, action: ShapeAction): ShapeState {
  switch (action.type) {
    case 'reset':
      return SHAPE_INITIAL;
    case 'setPenalty':
      return { ...state, penalty: action.penalty };
    case 'setAlpha':
      return { ...state, alpha: Number.isFinite(action.alpha) ? clamp(action.alpha, SHAPE_ALPHA_RANGE) : state.alpha };
  }
}

/** The loss of the small example: half the squared distance to the lowest point. Its level lines are circles. */
export function shapeLoss(w: Point): number {
  return 0.5 * ((w.x - SHAPE_BEST.x) ** 2 + (w.y - SHAPE_BEST.y) ** 2);
}

function circle(centre: Point, radius: number): Point[] {
  return Array.from({ length: CIRCLE_POINTS }, (_, i) => {
    const angle = (2 * Math.PI * i) / (CIRCLE_POINTS - 1);
    return { x: centre.x + radius * Math.cos(angle), y: centre.y + radius * Math.sin(angle) };
  });
}

/** The loss seen from above, for the whole map. It never changes, so it is made once. */
export const SHAPE_MAP: PlotHeatmap = {
  values: Array.from({ length: MAP_CELLS }, (_, row) =>
    Array.from({ length: MAP_CELLS }, (_, column) =>
      shapeLoss({
        x: SHAPE_X_DOMAIN[0] + ((SHAPE_X_DOMAIN[1] - SHAPE_X_DOMAIN[0]) * (column + 0.5)) / MAP_CELLS,
        y: SHAPE_Y_DOMAIN[0] + ((SHAPE_Y_DOMAIN[1] - SHAPE_Y_DOMAIN[0]) * (row + 0.5)) / MAP_CELLS,
      }),
    ),
  ),
};

export type ShapeView = {
  /** the two weights that the penalised model ends with */
  solution: Point;
  /** all pairs of weights with the same penalty as the solution: a circle (ridge) or a diamond (lasso), as a closed path */
  region: Point[];
  /** all pairs of weights with the same loss as the solution: a circle around the lowest point */
  lossRing: Point[];
  zeroCount: number;
  loss: number;
};

export function shapeView(state: ShapeState): ShapeView {
  const { alpha } = state;
  // ridge: loss + (alpha / 2) * (w1² + w2²)   ->  both weights are divided by (1 + alpha)
  // lasso: loss + alpha * (|w1| + |w2|)       ->  alpha is taken off both weights, stopping at 0
  const solution: Point =
    state.penalty === 'ridge'
      ? { x: SHAPE_BEST.x / (1 + alpha), y: SHAPE_BEST.y / (1 + alpha) }
      : { x: softThreshold(SHAPE_BEST.x, alpha), y: softThreshold(SHAPE_BEST.y, alpha) };

  const budget = Math.abs(solution.x) + Math.abs(solution.y);
  const region =
    state.penalty === 'ridge'
      ? circle({ x: 0, y: 0 }, Math.hypot(solution.x, solution.y))
      : [{ x: budget, y: 0 }, { x: 0, y: budget }, { x: -budget, y: 0 }, { x: 0, y: -budget }, { x: budget, y: 0 }];

  return {
    solution,
    region,
    lossRing: circle(SHAPE_BEST, Math.hypot(solution.x - SHAPE_BEST.x, solution.y - SHAPE_BEST.y)),
    zeroCount: [solution.x, solution.y].filter((w) => w === 0).length,
    loss: shapeLoss(solution),
  };
}
