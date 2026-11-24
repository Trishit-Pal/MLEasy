// State and drawing data for the ridge / lasso / elastic net lesson, part 1: a degree 9 curve through 15 points, with a
// penalty on its nine weights. Part 2 (the circle and the diamond) is in penaltyShapeState.ts.

import { clamp, paddedDomain, type Domain } from '../components/plot/geometry';
import type { PlaygroundMessage } from '../components/plot/PlaygroundFrame';
import type { PlotBar } from '../components/plot/Plot2D';
import wavy from '../data/datasets/wavy.json';
import type { Point } from '../ml/linearRegression';
import { fitRegularized, polynomialTable, type Penalty } from '../ml/regularized';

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
