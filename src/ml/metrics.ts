// Numbers that say how good a model is. Tested against scikit-learn (tests/ml/metrics.test.ts).
// A metric that cannot be worked out (for example a division by zero) returns null, never NaN.

import type { Point } from './linearRegression';
import { mean, squaredDistances } from './stats';

// ---------- Predicting a number (regression) ----------

/** Mean absolute error: the average size of the errors. */
export function mae(yTrue: number[], yPred: number[]): number | null {
  if (yTrue.length === 0) return null;
  return mean(yTrue.map((y, i) => Math.abs(yPred[i] - y)));
}

/** Mean squared error: the average of the squared errors. */
export function meanSquaredError(yTrue: number[], yPred: number[]): number | null {
  if (yTrue.length === 0) return null;
  return mean(yTrue.map((y, i) => (yPred[i] - y) ** 2));
}

/** Root mean squared error: the square root of the MSE, so it is in the same units as y. */
export function rmse(yTrue: number[], yPred: number[]): number | null {
  const value = meanSquaredError(yTrue, yPred);
  return value === null ? null : Math.sqrt(value);
}

/**
 * R squared: 1 is perfect, 0 is "no better than always guessing the average".
 * It has no value when every real answer is the same.
 */
export function r2(yTrue: number[], yPred: number[]): number | null {
  if (yTrue.length === 0) return null;
  const average = mean(yTrue);
  const spread = yTrue.reduce((sum, y) => sum + (y - average) ** 2, 0);
  if (spread === 0) return null;
  const missed = yTrue.reduce((sum, y, i) => sum + (yPred[i] - y) ** 2, 0);
  return 1 - missed / spread;
}

// ---------- Choosing yes or no (classification) ----------

export type Confusion = {
  /** said yes, really yes */
  tp: number;
  /** said yes, really no */
  fp: number;
  /** said no, really no */
  tn: number;
  /** said no, really yes */
  fn: number;
};

/** Counts the four outcomes. A score at or above the threshold is a "yes". Labels are 1 (yes) or 0 (no). */
export function confusion(labels: number[], scores: number[], threshold: number): Confusion {
  const table: Confusion = { tp: 0, fp: 0, tn: 0, fn: 0 };
  labels.forEach((label, i) => {
    const saidYes = scores[i] >= threshold;
    if (saidYes && label === 1) table.tp++;
    else if (saidYes) table.fp++;
    else if (label === 1) table.fn++;
    else table.tn++;
  });
  return table;
}

const ratio = (top: number, bottom: number): number | null => (bottom === 0 ? null : top / bottom);

/** Share of all answers that were right. */
export function accuracy(t: Confusion): number | null {
  return ratio(t.tp + t.tn, t.tp + t.fp + t.tn + t.fn);
}

/** Of everything called "yes", the share that really was yes. No value when nothing was called yes. */
export function precision(t: Confusion): number | null {
  return ratio(t.tp, t.tp + t.fp);
}

/** Of everything that really was yes, the share that was found. No value when there is no real yes. */
export function recall(t: Confusion): number | null {
  return ratio(t.tp, t.tp + t.fn);
}

/** F1: one number that is high only when precision and recall are both high. */
export function f1(t: Confusion): number | null {
  const p = precision(t);
  const r = recall(t);
  if (p === null || r === null) return null;
  return ratio(2 * p * r, p + r);
}

export type RocPoint = {
  /** false positive rate: share of the real "no" examples wrongly called yes */
  fpr: number;
  /** true positive rate (the same thing as recall) */
  tpr: number;
  /** a score at or above this is called "yes" */
  threshold: number;
};

/**
 * The ROC curve: one point for every useful threshold, from "call nothing yes" (0, 0)
 * to "call everything yes" (1, 1). Empty when only one class is present.
 */
export function rocCurve(labels: number[], scores: number[]): RocPoint[] {
  const positives = labels.filter((label) => label === 1).length;
  const negatives = labels.length - positives;
  if (positives === 0 || negatives === 0) return [];

  const order = labels.map((_, i) => i).sort((a, b) => scores[b] - scores[a]);
  const curve: RocPoint[] = [{ fpr: 0, tpr: 0, threshold: Infinity }];
  let tp = 0;
  let fp = 0;
  for (let i = 0; i < order.length; i++) {
    if (labels[order[i]] === 1) tp++;
    else fp++;
    const isLastOfTie = i === order.length - 1 || scores[order[i + 1]] !== scores[order[i]];
    if (isLastOfTie) curve.push({ fpr: fp / negatives, tpr: tp / positives, threshold: scores[order[i]] });
  }
  return curve;
}

/** Area under the ROC curve: 1 is perfect, 0.5 is no better than a coin. No value for an empty curve. */
export function areaUnderCurve(curve: RocPoint[]): number | null {
  if (curve.length < 2) return null;
  let area = 0;
  for (let i = 1; i < curve.length; i++) {
    area += ((curve[i].fpr - curve[i - 1].fpr) * (curve[i].tpr + curve[i - 1].tpr)) / 2;
  }
  return area;
}

// ---------- Pictures of data with many inputs ----------

/**
 * How well a picture keeps the neighbours, between 0 and 1 (as scikit-learn's `trustworthiness`):
 * it is lowered for every point that is among the k closest in the picture but was not among the k closest in the data,
 * the more so the farther away that point really was.
 */
export function trustworthiness(rows: number[][], layout: Point[], k: number): number {
  const n = rows.length;
  if (n < 2 * k + 2 || k < 1) return 1;
  const data = squaredDistances(rows);
  let penalty = 0;
  for (let i = 0; i < n; i++) {
    const others = rows.map((_, j) => j).filter((j) => j !== i);
    const byData = others.slice().sort((a, b) => data[i][a] - data[i][b] || a - b);
    const rank = new Map(byData.map((j, position) => [j, position + 1])); // 1 = the closest in the data
    const flat = (j: number) => (layout[i].x - layout[j].x) * (layout[i].x - layout[j].x) + (layout[i].y - layout[j].y) * (layout[i].y - layout[j].y);
    const byPicture = others.slice().sort((a, b) => flat(a) - flat(b) || a - b).slice(0, k);
    for (const j of byPicture) penalty += Math.max(0, rank.get(j)! - k);
  }
  return 1 - (2 / (n * k * (2 * n - 3 * k - 1))) * penalty;
}
