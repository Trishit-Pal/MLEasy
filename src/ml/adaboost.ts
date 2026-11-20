// AdaBoost for two groups with "stumps" (trees that ask one question only).
// Each round fits a stump to the points, where the points that earlier stumps got wrong weigh more.
// Tested round by round against scikit-learn's AdaBoostClassifier (tests/ml/adaboost.test.ts).
// Group 1 is one side (+1); every other group is the other side (-1).

import type { Labelled } from './classData';
import type { Point } from './linearRegression';
import { buildClassTree } from './tree';

export const MAX_ROUNDS = 100;
/** An error is never taken as exactly 0, so that the say of a perfect stump stays a finite number. */
const SMALLEST_ERROR = 1e-10;

export type BoostStage = {
  /** the stump asks: is this input (0 = x, 1 = y) at most the threshold? */
  feature: 0 | 1;
  threshold: number;
  /** the group (0 or 1) that the stump answers on the "yes" side and on the "no" side */
  leftSide: number;
  rightSide: number;
  /** the total weight of the points that this stump gets wrong (the weights add up to 1) */
  error: number;
  /** the say of this stump in the final vote: 0.5 × ln((1 − error) ÷ error) */
  alpha: number;
  /** the weight of every point AFTER this round; they add up to 1 */
  weights: number[];
};

export type BoostRun = {
  stages: BoostStage[];
  stoppedBecause: 'rounds' | 'perfect' | 'no-better-than-chance';
};

const answerOf = (stage: Pick<BoostStage, 'feature' | 'threshold' | 'leftSide' | 'rightSide'>, p: Point) =>
  (stage.feature === 0 ? p.x : p.y) <= stage.threshold ? stage.leftSide : stage.rightSide;

/** Runs up to `rounds` rounds. It stops earlier when a stump makes no mistake, or when no stump beats a coin flip. */
export function runAdaBoost(points: Labelled[], rounds: number): BoostRun {
  const wanted = Number.isFinite(rounds) ? Math.min(MAX_ROUNDS, Math.max(0, Math.round(rounds))) : 0;
  const groups = points.map((p) => (p.label === 1 ? 1 : 0));
  const stages: BoostStage[] = [];
  if (!groups.includes(1) || !groups.includes(0)) return { stages, stoppedBecause: 'rounds' };

  const twoGroups = points.map((p, i) => ({ x: p.x, y: p.y, label: groups[i] }));
  let weights = points.map(() => 1 / points.length);

  for (let round = 0; round < wanted; round++) {
    const tree = buildClassTree(twoGroups, 2, { maxDepth: 1, weights });
    const stump =
      tree.kind === 'split'
        ? { feature: tree.feature, threshold: tree.threshold, leftSide: tree.left.value, rightSide: tree.right.value }
        : { feature: 0 as const, threshold: Infinity, leftSide: tree.value, rightSide: tree.value }; // no question possible: one answer for all

    const isWrong = twoGroups.map((p) => answerOf(stump, p) !== p.label);
    const error = weights.reduce((sum, w, i) => sum + (isWrong[i] ? w : 0), 0);
    if (error >= 0.5 - 1e-12) return { stages, stoppedBecause: 'no-better-than-chance' };

    const safeError = Math.max(SMALLEST_ERROR, error);
    const alpha = 0.5 * Math.log((1 - safeError) / safeError);
    // points that were wrong become heavier, points that were right become lighter; then the weights are scaled to add up to 1
    const raised = weights.map((w, i) => w * Math.exp(isWrong[i] ? alpha : -alpha));
    const total = raised.reduce((sum, w) => sum + w, 0);
    weights = error === 0 ? weights : raised.map((w) => w / total);

    stages.push({ ...stump, error, alpha, weights });
    if (error === 0) return { stages, stoppedBecause: 'perfect' };
  }
  return { stages, stoppedBecause: 'rounds' };
}

/** The sum of the answers (+1 for group 1, -1 for group 0) of the first `upTo` stumps, each times its say. */
export function adaBoostScore(stages: BoostStage[], p: Point, upTo = stages.length): number {
  let score = 0;
  for (let i = 0; i < Math.min(stages.length, Math.max(0, upTo)); i++) score += stages[i].alpha * (answerOf(stages[i], p) === 1 ? 1 : -1);
  return score;
}

/** Group 1 when the score is above 0, else group 0. */
export function adaBoostPredict(stages: BoostStage[], p: Point, upTo = stages.length): number {
  return adaBoostScore(stages, p, upTo) > 0 ? 1 : 0;
}
