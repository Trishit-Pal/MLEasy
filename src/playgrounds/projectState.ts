// State and drawing data for the playground of the full project lesson.
// Nothing is trained here: everything comes from the saved results of python/full-project/project.py.
// Only the confusion matrix is worked out again, for the threshold the learner picks.

import type { PlotPath, PlotPoint, PointShape } from '../components/plot/Plot2D';
import results from '../../python/full-project/results.json';
import type { Point } from '../ml/linearRegression';
import { accuracy, confusion, precision, recall, type Confusion } from '../ml/metrics';

const meanOf = (values: number[]) => values.reduce((sum, v) => sum + v, 0) / values.length;

/** Cross-validation accuracy of each model on the 5 folds of the training rows, and its mean. */
export const MODELS = results.models.map((m) => ({ name: m.name, folds: m.folds, mean: meanOf(m.folds) }));
/** Cross-validation accuracy of always saying "stays". */
export const BASELINE: number = results.baseline;
/** The random forest with and without the column that leaks the answer. */
export const LEAK = {
  with: results.leak.with,
  without: results.leak.without,
  withMean: meanOf(results.leak.with),
  withoutMean: meanOf(results.leak.without),
};
/** The test rows: the real answers (1 = left), the chance of leaving given by the tuned model, and its scores. */
export const TEST = {
  rows: results.test.labels.length,
  labels: results.test.labels,
  chances: results.test.chances,
  accuracy: results.test.accuracy,
  baseline: results.test.baseline,
};

export type Show = 'models' | 'mistakes' | 'leak';
export type State = { show: Show; threshold: number };
export type Action = { type: 'reset' } | { type: 'show'; show: Show } | { type: 'setThreshold'; threshold: number };

export const INITIAL: State = { show: 'models', threshold: 0.5 };

export function reduce(state: State, action: Action): State {
  switch (action.type) {
    case 'reset':
      return INITIAL;
    case 'show':
      return { ...state, show: action.show };
    case 'setThreshold':
      if (Number.isNaN(action.threshold)) return state;
      return { ...state, threshold: Math.min(1, Math.max(0, action.threshold)) };
  }
}

export type View = { table: Confusion; precision: number | null; recall: number | null; accuracy: number | null };

/** The test rows sorted by the threshold: a chance at or above it means "will leave". */
export function view(state: State): View {
  const table = confusion(TEST.labels, TEST.chances, state.threshold);
  return { table, precision: precision(table), recall: recall(table), accuracy: accuracy(table) };
}

const CURVE_STEPS = 100;
const curvePoints = (metric: (t: Confusion) => number | null): Point[] =>
  Array.from({ length: CURVE_STEPS + 1 }, (_, i) => {
    const x = i / CURVE_STEPS;
    const y = metric(confusion(TEST.labels, TEST.chances, x));
    return y === null ? null : { x, y };
  }).filter((p): p is Point => p !== null);

/** Precision and recall for every threshold from 0 to 1 (a threshold where one has no value is left out). */
export const CURVES = { precision: curvePoints(precision), recall: curvePoints(recall) };

const SHAPES: PointShape[] = ['circle', 'square', 'triangle', 'diamond'];

/** One line per model through its five fold scores, with a mark on each fold. */
function foldPaths(rows: { name: string; folds: number[] }[], firstSeries: number) {
  const paths: PlotPath[] = rows.map((row, i) => ({
    id: row.name,
    points: row.folds.map((y, fold) => ({ x: fold + 1, y })),
    series: firstSeries + i,
    label: row.name,
  }));
  const points: PlotPoint[] = rows.flatMap((row, i) =>
    row.folds.map((y, fold) => ({ x: fold + 1, y, series: firstSeries + i, shape: SHAPES[firstSeries + i] })),
  );
  return { paths, points };
}

/** The fold scores of the three models, for the first graph. */
export const MODEL_PLOT = foldPaths(MODELS, 0);

const LEAK_ROWS = [
  { name: 'random forest without the leaking column', folds: LEAK.without },
  { name: 'random forest with days_since_last_payment', folds: LEAK.with },
];
/** The fold scores of the forest with and without the leaking column. */
export const LEAK_PLOT = foldPaths(LEAK_ROWS, 1);

/** The precision and recall curves over the threshold. */
export const CURVE_PATHS: PlotPath[] = [
  { id: 'recall', points: CURVES.recall, series: 0, label: 'Recall: share of leaving customers found' },
  { id: 'precision', points: CURVES.precision, series: 1, label: 'Precision: share of warnings that are right' },
];
