// State and drawing data for the train/test split and cross-validation playground.
// A line is always fitted to the training points only, and judged on the test points.

import { HOURS_SCORE } from '../ml/datasets';
import { fitExact, mse, type Line, type Point } from '../ml/linearRegression';
import { kFolds, trainTestSplit } from '../ml/split';

export const POINTS: Point[] = HOURS_SCORE;
export const POINT_COUNT = POINTS.length;
const MIN_K = 2;
const MAX_K = 10;
/** A line needs at least 2 training points, so at most this share can be kept for testing. */
const MAX_TEST_SHARE = (POINT_COUNT - 2) / POINT_COUNT;

export type Mode = 'holdout' | 'kfold';
export type State = { mode: Mode; testShare: number; seed: number; k: number; fold: number };
export type Action =
  | { type: 'reset' }
  | { type: 'setMode'; mode: Mode }
  | { type: 'setTestShare'; testShare: number }
  | { type: 'shuffle' }
  | { type: 'setK'; k: number }
  | { type: 'setFold'; fold: number };

export const INITIAL: State = { mode: 'holdout', testShare: 0.3, seed: 1, k: 5, fold: 0 };

const within = (value: number, low: number, high: number) => Math.min(high, Math.max(low, value));

export function reduce(state: State, action: Action): State {
  switch (action.type) {
    case 'reset':
      return INITIAL;
    case 'setMode':
      return { ...state, mode: action.mode };
    case 'setTestShare':
      return { ...state, testShare: Number.isFinite(action.testShare) ? within(action.testShare, 0, MAX_TEST_SHARE) : INITIAL.testShare };
    case 'shuffle':
      return { ...state, seed: state.seed + 1 };
    case 'setK': {
      const k = within(Math.round(action.k), MIN_K, MAX_K);
      return { ...state, k, fold: Math.min(state.fold, k - 1) };
    }
    case 'setFold':
      return { ...state, fold: within(Math.round(action.fold), 0, state.k - 1) };
  }
}

export type FoldResult = { size: number; testLoss: number };

export type View = {
  train: Point[];
  test: Point[];
  /** the line fitted to the training points; null only if they cannot be fitted */
  line: Line | null;
  trainLoss: number | null;
  testLoss: number | null;
  /** k-fold mode: the test loss of every fold. Empty in one-split mode. */
  folds: FoldResult[];
  averageTestLoss: number | null;
  /** the smallest and the largest fold loss, to show how much the folds differ */
  foldRange: [number, number] | null;
};

function judge(train: Point[], test: Point[]) {
  const line = fitExact(train);
  return { line, trainLoss: line ? mse(train, line) : null, testLoss: line && test.length > 0 ? mse(test, line) : null };
}

export function view(state: State): View {
  if (state.mode === 'holdout') {
    const { train, test } = trainTestSplit(POINTS, state.testShare, state.seed);
    return { train, test, ...judge(train, test), folds: [], averageTestLoss: null, foldRange: null };
  }

  const folds = kFolds(POINT_COUNT, state.k, state.seed);
  const parts = folds.map((testIndex) => {
    const inTest = new Set(testIndex);
    return { train: POINTS.filter((_, i) => !inTest.has(i)), test: testIndex.map((i) => POINTS[i]) };
  });
  const results = parts.map(({ train, test }) => ({ size: test.length, ...judge(train, test) }));
  const losses = results.map((r) => r.testLoss).filter((loss): loss is number => loss !== null);
  const shownFold = Math.min(state.fold, parts.length - 1);

  return {
    ...parts[shownFold],
    line: results[shownFold].line,
    trainLoss: results[shownFold].trainLoss,
    testLoss: results[shownFold].testLoss,
    folds: results.map((r) => ({ size: r.size, testLoss: r.testLoss ?? 0 })),
    averageTestLoss: losses.length > 0 ? losses.reduce((sum, loss) => sum + loss, 0) / losses.length : null,
    foldRange: losses.length > 0 ? [Math.min(...losses), Math.max(...losses)] : null,
  };
}
