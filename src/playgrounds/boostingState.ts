// State and drawing data for the gradient boosting lesson.
// Part 1: one input. The rounds are played back: the model so far, the errors that are left, the small tree fitted to them.
// Part 2: two inputs. The sum of small trees as a surface in 3D.

import { clamp, type Domain } from '../components/plot/geometry';
import type { PlaygroundMessage } from '../components/plot/PlaygroundFrame';
import type { PlotPoint } from '../components/plot/Plot2D';
import { boostedPredict, runGradientBoosting, stagedLoss, type BoostedModel } from '../ml/gradientBoosting';
import type { Point } from '../ml/linearRegression';
import { predictTree, type TreeNode } from '../ml/tree';
import { AGE_DOMAIN, PEOPLE, PEOPLE_ANSWERS, PEOPLE_INPUTS, SALARY_DOMAIN, STAIRS_GRID, WAVY, WAVY_X_DOMAIN, WAVY_Y_DOMAIN, thresholdsOf } from './treeState';

// ---------- Part 1: one input ----------

/** Every fourth point is kept aside as a test point. The Python snippets make the same split. */
const isTestPoint = (index: number) => index % 4 === 3;
export const TRAIN_POINTS: Point[] = WAVY.filter((_, i) => !isTestPoint(i));
export const TEST_POINTS: Point[] = WAVY.filter((_, i) => isTestPoint(i));
const TEST_INPUTS = TEST_POINTS.map((p) => ({ x: p.x, y: 0 }));
const TEST_ANSWERS = TEST_POINTS.map((p) => p.y);

export const RATE_RANGE: Domain = [0.01, 1];
export const DEPTH_RANGE: Domain = [1, 4];
export const TREES_RANGE: Domain = [1, 100];
export const POINT_CAP = 60;
const SHOW_LAST = 9999;

export type State = {
  /** the training points; the learner can add and drag them */
  train: Point[];
  learningRate: number;
  maxDepth: number;
  trees: number;
  /** how many trees are shown; clamped to the number of trees */
  stepIndex: number;
};

export type Action =
  | { type: 'reset' }
  | { type: 'setLearningRate'; learningRate: number }
  | { type: 'setMaxDepth'; maxDepth: number }
  | { type: 'setTrees'; trees: number }
  | { type: 'setStepIndex'; i: number }
  | { type: 'addPoint'; p: Point }
  | { type: 'movePoint'; index: number; p: Point };

export const INITIAL: State = { train: TRAIN_POINTS, learningRate: 0.1, maxDepth: 2, trees: 100, stepIndex: SHOW_LAST };

const inGraph = (p: Point): Point => ({ x: clamp(p.x, WAVY_X_DOMAIN), y: clamp(p.y, WAVY_Y_DOMAIN) });
const isPoint = (p: Point) => Number.isFinite(p.x) && Number.isFinite(p.y);
const whole = (value: number, range: Domain, fallback: number) => (Number.isFinite(value) ? Math.round(clamp(value, range)) : fallback);

export function reduce(state: State, action: Action): State {
  switch (action.type) {
    case 'reset':
      return INITIAL;
    case 'setLearningRate':
      return { ...state, learningRate: Number.isFinite(action.learningRate) ? clamp(action.learningRate, RATE_RANGE) : state.learningRate, stepIndex: SHOW_LAST };
    case 'setMaxDepth':
      return { ...state, maxDepth: whole(action.maxDepth, DEPTH_RANGE, state.maxDepth), stepIndex: SHOW_LAST };
    case 'setTrees':
      return { ...state, trees: whole(action.trees, TREES_RANGE, state.trees), stepIndex: SHOW_LAST };
    case 'setStepIndex':
      return { ...state, stepIndex: Number.isFinite(action.i) ? Math.max(0, Math.round(action.i)) : state.stepIndex };
    case 'addPoint':
      if (!isPoint(action.p) || state.train.length >= POINT_CAP) return state;
      return { ...state, train: [...state.train, inGraph(action.p)], stepIndex: SHOW_LAST };
    case 'movePoint':
      if (!isPoint(action.p) || !(action.index >= 0 && action.index < state.train.length)) return state;
      return { ...state, train: state.train.map((p, i) => (i === action.index ? inGraph(action.p) : p)), stepIndex: SHOW_LAST };
  }
}

export type Run = {
  model: BoostedModel;
  /** the mean squared error after 0, 1, 2, … trees */
  trainLoss: number[];
  testLoss: number[];
  /** the number of trees with the smallest test loss */
  bestTrees: number;
  /** the biggest error of a training point in any round, for the axis of the errors graph */
  biggestResidual: number;
};

/** All the rounds for the current data and settings. It does not depend on which round is shown. */
export function computeRun(state: State): Run {
  const inputs = state.train.map((p) => ({ x: p.x, y: 0 }));
  const answers = state.train.map((p) => p.y);
  const model = runGradientBoosting(inputs, answers, { trees: state.trees, learningRate: state.learningRate, maxDepth: state.maxDepth });
  const testLoss = stagedLoss(model, TEST_INPUTS, TEST_ANSWERS);

  const predictions = answers.map(() => model.start);
  let biggestResidual = Math.max(0, ...answers.map((answer) => Math.abs(answer - model.start)));
  for (const tree of model.trees) {
    inputs.forEach((p, i) => (predictions[i] += model.learningRate * predictTree(tree, p)));
    biggestResidual = Math.max(biggestResidual, ...answers.map((answer, i) => Math.abs(answer - predictions[i])));
  }
  return { model, trainLoss: stagedLoss(model, inputs, answers), testLoss, bestTrees: testLoss.indexOf(Math.min(...testLoss)), biggestResidual };
}

/** A model made of trees over one input, as a path of flat pieces with a jump at every question. */
export function stepPath(trees: TreeNode[], heightAt: (x: number) => number): Point[] {
  const cuts = [...new Set(trees.flatMap(thresholdsOf))].filter((x) => x > WAVY_X_DOMAIN[0] && x < WAVY_X_DOMAIN[1]).sort((a, b) => a - b);
  const edges = [WAVY_X_DOMAIN[0], ...cuts, WAVY_X_DOMAIN[1]];
  const path: Point[] = [];
  for (let i = 0; i < edges.length - 1; i++) {
    const height = heightAt((edges[i] + edges[i + 1]) / 2);
    path.push({ x: edges[i], y: height }, { x: edges[i + 1], y: height });
  }
  return path;
}

export type View = {
  /** the training points first (they can be moved), then the test points */
  points: PlotPoint[];
  trainCount: number;
  movable: number[];
  xDomain: Domain;
  yDomain: Domain;
  step: number;
  lastStep: number;
  /** the model after the shown number of trees */
  modelPath: Point[];
  /** for every training point: the error that was left BEFORE the shown tree (answer minus prediction) */
  residualPoints: PlotPoint[];
  residualDomain: Domain;
  /** the tree of the shown round, which was fitted to those errors; null before the first round */
  treePath: Point[] | null;
  lossTrain: Point[];
  lossTest: Point[];
  lossTop: number;
  /** the losses after the shown number of trees */
  trainLoss: number;
  testLoss: number;
  bestTrees: number;
  bestTestLoss: number;
  /** true when the test loss is lowest at the very last tree: more trees would probably still help */
  isStillFalling: boolean;
  message: PlaygroundMessage | null;
};

export function view(state: State, run: Run = computeRun(state)): View {
  const { model } = run;
  const lastStep = model.trees.length;
  const step = Math.min(state.stepIndex, lastStep);
  const before = Math.max(0, step - 1);
  const top = Math.max(5, Math.ceil((run.biggestResidual * 1.05) / 5) * 5);
  const shownTree = step > 0 ? model.trees[step - 1] : null;

  return {
    points: [
      ...state.train.map((p, i): PlotPoint => ({ x: p.x, y: p.y, series: 0, kind: i >= TRAIN_POINTS.length ? 'added' : 'data' })),
      ...TEST_POINTS.map((p): PlotPoint => ({ x: p.x, y: p.y, series: 1, shape: 'square' })),
    ],
    trainCount: state.train.length,
    movable: state.train.map((_, i) => i),
    xDomain: WAVY_X_DOMAIN,
    yDomain: WAVY_Y_DOMAIN,
    step,
    lastStep,
    modelPath: stepPath(model.trees.slice(0, step), (x) => boostedPredict(model, { x, y: 0 }, step)),
    residualPoints: state.train.map((p) => ({ x: p.x, y: p.y - boostedPredict(model, { x: p.x, y: 0 }, before), series: 0 })),
    residualDomain: [-top, top],
    treePath: shownTree ? stepPath([shownTree], (x) => predictTree(shownTree, { x, y: 0 })) : null,
    lossTrain: run.trainLoss.map((y, x) => ({ x, y })),
    lossTest: run.testLoss.map((y, x) => ({ x, y })),
    lossTop: Math.max(1, ...run.trainLoss, ...run.testLoss) * 1.05,
    trainLoss: run.trainLoss[step],
    testLoss: run.testLoss[step],
    bestTrees: run.bestTrees,
    bestTestLoss: run.testLoss[run.bestTrees],
    isStillFalling: run.bestTrees === lastStep,
    message: state.train.length >= POINT_CAP ? { tone: 'info', text: `The graph holds at most ${POINT_CAP} training points.` } : null,
  };
}

// ---------- Part 2: two inputs, the sum of trees as a surface ----------

export const SURFACE_ROUNDS_RANGE: Domain = [0, 50];
const SURFACE_SETTINGS = { learningRate: 0.3, maxDepth: 2 };

export type SurfaceState = { rounds: number };
export type SurfaceAction = { type: 'reset' } | { type: 'setRounds'; rounds: number };
export const SURFACE_INITIAL: SurfaceState = { rounds: 5 };

export function reduceSurface(state: SurfaceState, action: SurfaceAction): SurfaceState {
  if (action.type === 'reset') return SURFACE_INITIAL;
  return { rounds: whole(action.rounds, SURFACE_ROUNDS_RANGE, state.rounds) };
}

/** All 50 trees. The slider only chooses how many of them are added up. */
export function computeSurfaceModel(_state: SurfaceState = SURFACE_INITIAL): BoostedModel {
  return runGradientBoosting(PEOPLE_INPUTS, PEOPLE_ANSWERS, { trees: SURFACE_ROUNDS_RANGE[1], ...SURFACE_SETTINGS });
}

export type SurfaceView = {
  surface: { x: number[]; y: number[]; z: number[][]; points: { x: number; y: number; z: number }[] };
  /** mean squared error on the people */
  loss: number;
};

export function surfaceView(state: SurfaceState, model: BoostedModel = computeSurfaceModel(state)): SurfaceView {
  const along = ([low, high]: Domain) => Array.from({ length: STAIRS_GRID }, (_, i) => low + ((high - low) * i) / (STAIRS_GRID - 1));
  const x = along(AGE_DOMAIN);
  const y = along(SALARY_DOMAIN);
  return {
    surface: { x, y, z: y.map((yy) => x.map((xx) => boostedPredict(model, { x: xx, y: yy }, state.rounds))), points: PEOPLE },
    loss: stagedLoss(model, PEOPLE_INPUTS, PEOPLE_ANSWERS)[state.rounds],
  };
}
