// State and drawing data for the two playgrounds of the metrics lesson:
// one for models that predict a number, one for models that say yes or no.

import scores from '../data/datasets/scores.json';
import { HOURS_SCORE } from '../ml/datasets';
import { fitExact, type Line, type Point } from '../ml/linearRegression';
import { accuracy, areaUnderCurve, confusion, f1, mae, meanSquaredError, precision, r2, recall, rmse, rocCurve, type Confusion } from '../ml/metrics';

// ---------- Predicting a number ----------

export type RegressionState = Line & { points: Point[] };
export type RegressionAction =
  | { type: 'reset' }
  | { type: 'setW'; w: number }
  | { type: 'setB'; b: number }
  | { type: 'useBest' }
  | { type: 'movePoint'; index: number; p: Point };

/** A line that is clearly not the best one, so there are errors to measure. */
export const REGRESSION_INITIAL: RegressionState = { w: 5, b: 20, points: HOURS_SCORE };

export function reduceRegression(state: RegressionState, action: RegressionAction): RegressionState {
  switch (action.type) {
    case 'reset':
      return REGRESSION_INITIAL;
    case 'setW':
      return { ...state, w: action.w };
    case 'setB':
      return { ...state, b: action.b };
    case 'useBest': {
      const best = fitExact(state.points);
      return best ? { ...state, ...best } : state;
    }
    case 'movePoint':
      return { ...state, points: state.points.map((p, i) => (i === action.index ? action.p : p)) };
  }
}

export type RegressionView = { mae: number | null; mse: number | null; rmse: number | null; r2: number | null };

export function regressionView(state: RegressionState): RegressionView {
  const yTrue = state.points.map((p) => p.y);
  const yPred = state.points.map((p) => state.w * p.x + state.b);
  return { mae: mae(yTrue, yPred), mse: meanSquaredError(yTrue, yPred), rmse: rmse(yTrue, yPred), r2: r2(yTrue, yPred) };
}

// ---------- Saying yes or no ----------

/** 40 examples from a pretend classifier: its score (0 to 1) and the real answer (1 = yes, 0 = no). */
export const EXAMPLES: { score: number; label: number }[] = scores;
const LABELS = EXAMPLES.map((e) => e.label);
const SCORES = EXAMPLES.map((e) => e.score);
const ROC = rocCurve(LABELS, SCORES);
const ROC_POINTS: Point[] = ROC.map((p) => ({ x: p.fpr, y: p.tpr }));
const AUC = areaUnderCurve(ROC);

export type ClassificationView = {
  table: Confusion;
  accuracy: number | null;
  precision: number | null;
  recall: number | null;
  f1: number | null;
  /** plain sentences that explain why a metric has no value */
  notes: string[];
  /** the whole ROC curve: x = false positive rate, y = true positive rate (recall) */
  roc: Point[];
  /** where the chosen threshold sits on the ROC curve */
  current: Point;
  auc: number | null;
};

export function classificationView(threshold: number): ClassificationView {
  const table = confusion(LABELS, SCORES, threshold);
  const p = precision(table);
  const r = recall(table);
  const negatives = table.fp + table.tn;

  const notes: string[] = [];
  if (p === null) {
    notes.push('Nothing is called "yes" at this threshold, so precision cannot be worked out. F1 needs precision, so it has no value either.');
  }
  if (r === null) notes.push('There is no real "yes" example, so recall cannot be worked out. F1 needs recall, so it has no value either.');

  return {
    table,
    accuracy: accuracy(table),
    precision: p,
    recall: r,
    f1: f1(table),
    notes,
    roc: ROC_POINTS,
    current: { x: negatives === 0 ? 0 : table.fp / negatives, y: r ?? 0 },
    auc: AUC,
  };
}
