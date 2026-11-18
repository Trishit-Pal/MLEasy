// State and drawing data for the overfitting / underfitting playground.
// A curve of a chosen degree is fitted to the training points only. The test points show
// how well the curve does on data it has never seen.

import { clamp, type Domain } from '../components/plot/geometry';
import type { PlaygroundMessage } from '../components/plot/PlaygroundFrame';
import wavy from '../data/datasets/wavy.json';
import type { Point } from '../ml/linearRegression';
import { polyFit, polyLoss, polyPredict } from '../ml/polynomial';
import { shuffledIndexes } from '../ml/split';

/** 40 points that follow a wave, with some noise (made by python/datasets/make_datasets.py). */
export const ALL_POINTS: Point[] = wavy;
export const TEST_COUNT = 10;
export const MAX_DEGREE = 12;
export const X_DOMAIN: Domain = [0, 5];
export const Y_DOMAIN: Domain = [-5, 45];
const MIN_TRAIN = 4;
const MAX_TRAIN = ALL_POINTS.length - TEST_COUNT;
const CURVE_POINTS = 201;
/**
 * A test loss counts as clearly worse than the best one only when it is this many times as big AND this much higher.
 * The second rule matters when the best loss is small by luck: 5 against 3 is a big ratio but a small difference,
 * smaller than the scatter of the points themselves (a loss of about 9).
 */
const CLEARLY_WORSE = 1.5;
const CLEARLY_WORSE_BY = 8;
/** The loss graph is cut off here; a wildly overfitted curve can have a test loss in the millions. */
export const LOSS_CHART_MAX = 150;

export type State = { degree: number; trainCount: number; seed: number; showTruth: boolean };
export type Action =
  | { type: 'reset' }
  | { type: 'setDegree'; degree: number }
  | { type: 'setTrainCount'; trainCount: number }
  | { type: 'newSplit' }
  | { type: 'toggleTruth' };

export const INITIAL: State = { degree: 1, trainCount: 15, seed: 1, showTruth: false };

export function reduce(state: State, action: Action): State {
  switch (action.type) {
    case 'reset':
      return INITIAL;
    case 'setDegree':
      return { ...state, degree: Math.min(MAX_DEGREE, Math.max(0, Math.round(action.degree))) };
    case 'setTrainCount':
      return { ...state, trainCount: Math.min(MAX_TRAIN, Math.max(MIN_TRAIN, Math.round(action.trainCount))) };
    case 'newSplit':
      return { ...state, seed: state.seed + 1 };
    case 'toggleTruth':
      return { ...state, showTruth: !state.showTruth };
  }
}

/** The hidden pattern the data was made from (before the noise was added). */
export function truePattern(x: number): number {
  return 20 + 15 * Math.sin(1.3 * x);
}

export type Verdict = 'too-simple' | 'about-right' | 'too-flexible';

export type View = {
  train: Point[];
  test: Point[];
  /** the fitted curve, as points from the left edge of the graph to the right edge */
  curve: Point[];
  truth: Point[];
  /** the degree really used (cut down when there are too few training points) */
  usedDegree: number;
  trainLoss: number;
  testLoss: number;
  /** loss for every degree from 0 to MAX_DEGREE: x = degree, y = loss */
  trainLosses: Point[];
  testLosses: Point[];
  /** the degree with the smallest test loss */
  bestDegree: number;
  verdict: Verdict;
  message: PlaygroundMessage | null;
};

function xValues(): number[] {
  return Array.from({ length: CURVE_POINTS }, (_, i) => X_DOMAIN[0] + ((X_DOMAIN[1] - X_DOMAIN[0]) * i) / (CURVE_POINTS - 1));
}

export function view(state: State): View {
  const order = shuffledIndexes(ALL_POINTS.length, state.seed);
  const train = order.slice(0, state.trainCount).map((i) => ALL_POINTS[i]);
  const test = order.slice(-TEST_COUNT).map((i) => ALL_POINTS[i]);

  const trainLosses: Point[] = [];
  const testLosses: Point[] = [];
  for (let degree = 0; degree <= MAX_DEGREE; degree++) {
    const model = polyFit(train, degree)!;
    trainLosses.push({ x: degree, y: polyLoss(model, train) });
    testLosses.push({ x: degree, y: polyLoss(model, test) });
  }

  const model = polyFit(train, state.degree)!;
  const trainLoss = trainLosses[state.degree].y;
  const testLoss = testLosses[state.degree].y;
  const bestDegree = testLosses.reduce((best, p) => (p.y < testLosses[best].y ? p.x : best), 0);
  const bestTestLoss = testLosses[bestDegree].y;

  let verdict: Verdict = 'about-right';
  if (testLoss > CLEARLY_WORSE * bestTestLoss && testLoss - bestTestLoss > CLEARLY_WORSE_BY) verdict = model.degree < bestDegree ? 'too-simple' : 'too-flexible';

  // keep the curve's numbers sane: a wild curve is cut just outside the graph, where it is not drawn anyway
  const span = Y_DOMAIN[1] - Y_DOMAIN[0];
  const drawable: Domain = [Y_DOMAIN[0] - span, Y_DOMAIN[1] + span];
  const curve = xValues().map((x) => ({ x, y: clamp(polyPredict(model, x), drawable) }));

  const wasCut = model.degree < state.degree;
  const message: PlaygroundMessage | null = wasCut
    ? {
        tone: 'info',
        text: `With ${train.length} training points the degree cannot be higher than ${model.degree}, so degree ${model.degree} is used.`,
      }
    : null;

  return {
    train,
    test,
    curve,
    truth: xValues().map((x) => ({ x, y: truePattern(x) })),
    usedDegree: model.degree,
    trainLoss,
    testLoss,
    trainLosses,
    testLosses,
    bestDegree,
    verdict,
    message,
  };
}
