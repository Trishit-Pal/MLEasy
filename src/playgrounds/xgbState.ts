// State and drawing data for the XGBoost and LightGBM lesson, part 1: gradient boosting with the two extra settings, lambda
// and gamma, next to plain gradient boosting. Part 2 (the search with bins) is in binsState.ts.

import { clamp, type Domain } from '../components/plot/geometry';
import type { PlotPoint } from '../components/plot/Plot2D';
import { SHOW_LAST } from '../components/plot/playbackTiming';
import { boostedPredict, stagedLoss, type BoostedModel } from '../ml/gradientBoosting';
import type { Point } from '../ml/linearRegression';
import { leafCount } from '../ml/tree';
import { runXgb } from '../ml/xgb';
import { TEST_POINTS, TRAIN_POINTS, stepPath } from './boostingState';
import { WAVY_X_DOMAIN, WAVY_Y_DOMAIN } from './numberTreeState';

const flat = (p: Point): Point => ({ x: p.x, y: 0 });
const TRAIN_INPUTS = TRAIN_POINTS.map(flat);
export const TRAIN_ANSWERS = TRAIN_POINTS.map((p) => p.y);
const TEST_INPUTS = TEST_POINTS.map(flat);
const TEST_ANSWERS = TEST_POINTS.map((p) => p.y);

export const LAMBDA_RANGE: Domain = [0, 20];
export const GAMMA_RANGE: Domain = [0, 100];
export const DEPTH_RANGE: Domain = [1, 4];
/** Fixed for this playground: the default learning rate of XGBoost, and 100 trees. */
export const LEARNING_RATE = 0.3;
export const TREES = 100;

export type State = { lambda: number; gamma: number; maxDepth: number; stepIndex: number };
export type Action =
  | { type: 'reset' }
  | { type: 'setLambda'; lambda: number }
  | { type: 'setGamma'; gamma: number }
  | { type: 'setMaxDepth'; maxDepth: number }
  | { type: 'setStepIndex'; i: number };

export const INITIAL: State = { lambda: 1, gamma: 0, maxDepth: 3, stepIndex: SHOW_LAST };

/** The value inside the range; NaN keeps the old one (an infinite value goes to the nearest end). */
export const inRange = (value: number, range: Domain, fallback: number) => (Number.isNaN(value) ? fallback : clamp(value, range));

export function reduce(state: State, action: Action): State {
  switch (action.type) {
    case 'reset':
      return INITIAL;
    case 'setLambda':
      return { ...state, lambda: inRange(action.lambda, LAMBDA_RANGE, state.lambda), stepIndex: SHOW_LAST };
    case 'setGamma':
      return { ...state, gamma: inRange(action.gamma, GAMMA_RANGE, state.gamma), stepIndex: SHOW_LAST };
    case 'setMaxDepth':
      return { ...state, maxDepth: Math.round(inRange(action.maxDepth, DEPTH_RANGE, state.maxDepth)), stepIndex: SHOW_LAST };
    case 'setStepIndex':
      return { ...state, stepIndex: Number.isFinite(action.i) ? Math.max(0, Math.round(action.i)) : state.stepIndex };
  }
}

export type Run = { model: BoostedModel; trainLoss: number[]; testLoss: number[]; leaves: number; treesWithoutQuestion: number };

function runWith(lambda: number, gamma: number, maxDepth: number): Run {
  const model = runXgb(TRAIN_INPUTS, TRAIN_ANSWERS, { trees: TREES, learningRate: LEARNING_RATE, maxDepth, lambda, gamma });
  return {
    model,
    trainLoss: stagedLoss(model, TRAIN_INPUTS, TRAIN_ANSWERS),
    testLoss: stagedLoss(model, TEST_INPUTS, TEST_ANSWERS),
    leaves: model.trees.reduce((sum, tree) => sum + leafCount(tree), 0),
    treesWithoutQuestion: model.trees.filter((tree) => tree.kind === 'leaf').length,
  };
}

/** All the trees for the current settings. It does not depend on which tree is shown. */
export const computeRun = (state: State): Run => runWith(state.lambda, state.gamma, state.maxDepth);
/** The same run without the two extra settings: plain gradient boosting, to compare with. It depends on the depth only. */
export const computePlain = (state: State): Run => runWith(0, 0, state.maxDepth);

export type View = {
  /** training points (circles) and test points (squares) */
  points: PlotPoint[];
  xDomain: Domain;
  yDomain: Domain;
  step: number;
  lastStep: number;
  modelPath: Point[];
  lossTrain: Point[];
  lossTest: Point[];
  /** the test loss of plain gradient boosting with the same depth */
  lossPlain: Point[];
  lossTop: number;
  trainLoss: number;
  testLoss: number;
  bestTrees: number;
  bestTestLoss: number;
  /** all the leaves of all the trees together, with the two settings and without them */
  leaves: number;
  plainLeaves: number;
  /** trees that ask no question (gamma took every question away, or nothing was left to gain): one leaf, which changes the model very little */
  treesWithoutQuestion: number;
  plainFinalTestLoss: number;
};

export function view(state: State, run: Run = computeRun(state), plain: Run = computePlain(state)): View {
  const lastStep = run.model.trees.length;
  const step = Math.min(state.stepIndex, lastStep);
  const bestTestLoss = Math.min(...run.testLoss);
  const curve = (losses: number[]) => losses.map((y, x) => ({ x, y }));
  return {
    points: [
      ...TRAIN_POINTS.map((p): PlotPoint => ({ x: p.x, y: p.y, series: 0 })),
      ...TEST_POINTS.map((p): PlotPoint => ({ x: p.x, y: p.y, series: 1, shape: 'square' })),
    ],
    xDomain: WAVY_X_DOMAIN,
    yDomain: WAVY_Y_DOMAIN,
    step,
    lastStep,
    modelPath: stepPath(run.model.trees.slice(0, step), (x) => boostedPredict(run.model, { x, y: 0 }, step)),
    lossTrain: curve(run.trainLoss),
    lossTest: curve(run.testLoss),
    lossPlain: curve(plain.testLoss),
    lossTop: Math.max(1, ...run.trainLoss, ...run.testLoss, ...plain.testLoss) * 1.05,
    trainLoss: run.trainLoss[step],
    testLoss: run.testLoss[step],
    bestTrees: run.testLoss.indexOf(bestTestLoss),
    bestTestLoss,
    leaves: run.leaves,
    plainLeaves: plain.leaves,
    treesWithoutQuestion: run.treesWithoutQuestion,
    plainFinalTestLoss: plain.testLoss[plain.testLoss.length - 1],
  };
}
