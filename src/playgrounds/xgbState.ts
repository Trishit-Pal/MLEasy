// State and drawing data for the XGBoost and LightGBM lesson.
// Part 1: gradient boosting with the two extra settings, lambda and gamma, next to plain gradient boosting.
// Part 2: the search for the best question with bins.

import { clamp, type Domain } from '../components/plot/geometry';
import type { PlotBar, PlotPoint } from '../components/plot/Plot2D';
import { SHOW_LAST } from '../components/plot/playbackTiming';
import { boostedPredict, stagedLoss, type BoostedModel } from '../ml/gradientBoosting';
import type { Point } from '../ml/linearRegression';
import { leafCount } from '../ml/tree';
import { histogramSplits, runXgb, type SplitCandidate } from '../ml/xgb';
import { TEST_POINTS, TRAIN_POINTS, stepPath } from './boostingState';
import { WAVY_X_DOMAIN, WAVY_Y_DOMAIN } from './treeState';

const flat = (p: Point): Point => ({ x: p.x, y: 0 });
const TRAIN_INPUTS = TRAIN_POINTS.map(flat);
const TRAIN_ANSWERS = TRAIN_POINTS.map((p) => p.y);
const TEST_INPUTS = TEST_POINTS.map(flat);
const TEST_ANSWERS = TEST_POINTS.map((p) => p.y);

// ---------- Part 1: lambda and gamma ----------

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

const inRange = (value: number, range: Domain, fallback: number) => (Number.isNaN(value) ? fallback : clamp(value, range));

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

// ---------- Part 2: the search with bins ----------

export const BINS_RANGE: Domain = [2, 30];
const BINS_LAMBDA = 1;
const BAR_WIDTH = 0.05;
const TRAIN_XS = TRAIN_POINTS.map((p) => p.x);
const START = TRAIN_ANSWERS.reduce((sum, y) => sum + y, 0) / TRAIN_ANSWERS.length;
/** The errors that the first tree is fitted to: answer minus the mean. */
const FIRST_ERRORS = TRAIN_ANSWERS.map((y) => y - START);
const EXACT = histogramSplits(TRAIN_XS, FIRST_ERRORS, TRAIN_XS.length, BINS_LAMBDA);

export type BinsState = { bins: number };
export type BinsAction = { type: 'reset' } | { type: 'setBins'; bins: number };
export const BINS_INITIAL: BinsState = { bins: 8 };

export function reduceBins(state: BinsState, action: BinsAction): BinsState {
  if (action.type === 'reset') return BINS_INITIAL;
  return { bins: Math.round(inRange(action.bins, BINS_RANGE, state.bins)) };
}

export type BinsView = {
  xDomain: Domain;
  /** the gain of a question at every gap between two points: what the exact search looks at */
  curve: Point[];
  /** one bar for every place that the search with bins tries; the best one is not faint */
  bars: PlotBar[];
  best: SplitCandidate;
  exactBest: SplitCandidate;
  tried: number;
  exactTried: number;
  gainTop: number;
};

export function binsView(state: BinsState): BinsView {
  const found = histogramSplits(TRAIN_XS, FIRST_ERRORS, state.bins, BINS_LAMBDA);
  const best = found.best ?? EXACT.best!;
  return {
    xDomain: WAVY_X_DOMAIN,
    curve: EXACT.candidates.map((c) => ({ x: c.threshold, y: Math.max(0, c.gain) })).sort((a, b) => a.x - b.x),
    bars: found.candidates.map((c) => ({ x: c.threshold, width: BAR_WIDTH, height: Math.max(0, c.gain), series: 2, faint: c !== best })),
    best,
    exactBest: EXACT.best!,
    tried: found.candidates.length,
    exactTried: EXACT.candidates.length,
    gainTop: EXACT.best!.gain * 1.1,
  };
}
