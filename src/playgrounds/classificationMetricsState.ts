// State and drawing data for the metrics lesson, part 2: a model that says yes or no, measured at a threshold.

import scores from '../data/datasets/scores.json';
import type { Point } from '../ml/linearRegression';
import { accuracy, areaUnderCurve, confusion, f1, precision, recall, rocCurve, type Confusion } from '../ml/metrics';

/** 40 examples from a pretend classifier: its score (0 to 1) and the real answer (1 = yes, 0 = no). */
export const EXAMPLES: { score: number; label: number }[] = scores;
const LABELS = EXAMPLES.map((e) => e.label);
const SCORES = EXAMPLES.map((e) => e.score);
const ROC = rocCurve(LABELS, SCORES);
const ROC_POINTS: Point[] = ROC.map((p) => ({ x: p.fpr, y: p.tpr }));
const AUC = areaUnderCurve(ROC);

export type View = {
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

export function view(threshold: number): View {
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
