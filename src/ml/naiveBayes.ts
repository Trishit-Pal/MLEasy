// Gaussian naive Bayes for two inputs: every group is described by its share of the points and by one bell curve
// for each input. Tested against scikit-learn's GaussianNB (tests/ml/naiveBayes.test.ts).

import type { Labelled } from './classData';
import type { Point } from './linearRegression';
import { normalPdf } from './probability';

/** The three numbers that are multiplied for one group: its share, and how well each input fits its bell curve. */
export type BayesParts = { prior: number; fitX: number; fitY: number };

export type GaussianNB = {
  /** priors[group]: the share of the points that belong to the group (0 for a group without points) */
  priors: number[];
  /** the centre of each group: the average of its points */
  means: Point[];
  /** the variance (the squared spread) of each group, for each input */
  variances: Point[];
  parts(p: Point): BayesParts[];
  /** the chance of every group for one point; they add up to 1 */
  chances(p: Point): number[];
  /** the group with the highest chance; a tie goes to the lower group number */
  predict(p: Point): number;
};

/** scikit-learn adds this share of the largest variance in the data to every variance, so that none is ever 0. */
const SMOOTHING = 1e-9;
/** Used when all the points are at one place, so that even the smoothing above adds nothing. */
const SMALLEST_VARIANCE = 1e-9;

const mean = (values: number[]) => values.reduce((sum, v) => sum + v, 0) / values.length;
const variance = (values: number[]) => {
  const centre = mean(values);
  return mean(values.map((v) => (v - centre) ** 2));
};

/** Learns the model from labelled points. Returns null when the points hold fewer than two different groups. */
export function fitGaussianNB(points: Labelled[]): GaussianNB | null {
  if (new Set(points.map((p) => p.label)).size < 2) return null;
  const groups = Math.max(...points.map((p) => p.label)) + 1;
  const extra = SMOOTHING * Math.max(variance(points.map((p) => p.x)), variance(points.map((p) => p.y)));
  const safe = (value: number) => Math.max(SMALLEST_VARIANCE, value + extra);

  const priors: number[] = [];
  const means: Point[] = [];
  const variances: Point[] = [];
  for (let group = 0; group < groups; group++) {
    const members = points.filter((p) => p.label === group);
    priors.push(members.length / points.length);
    if (members.length === 0) {
      means.push({ x: 0, y: 0 });
      variances.push({ x: 1, y: 1 });
      continue;
    }
    means.push({ x: mean(members.map((p) => p.x)), y: mean(members.map((p) => p.y)) });
    variances.push({ x: safe(variance(members.map((p) => p.x))), y: safe(variance(members.map((p) => p.y))) });
  }

  const parts = (p: Point): BayesParts[] =>
    priors.map((prior, k) => ({
      prior,
      fitX: prior === 0 ? 0 : normalPdf(p.x, means[k].x, Math.sqrt(variances[k].x)),
      fitY: prior === 0 ? 0 : normalPdf(p.y, means[k].y, Math.sqrt(variances[k].y)),
    }));

  // The product of the three parts, as a logarithm: far away from the data the product itself would round to 0 for every group.
  const logScores = (p: Point) =>
    priors.map((prior, k) => {
      if (prior === 0) return -Infinity;
      const { x: vx, y: vy } = variances[k];
      return Math.log(prior) - 0.5 * Math.log(2 * Math.PI * vx) - (p.x - means[k].x) ** 2 / (2 * vx) - 0.5 * Math.log(2 * Math.PI * vy) - (p.y - means[k].y) ** 2 / (2 * vy);
    });

  const chances = (p: Point) => {
    const scores = logScores(p);
    const top = Math.max(...scores);
    const shares = scores.map((score) => Math.exp(score - top));
    const total = shares.reduce((sum, v) => sum + v, 0);
    return shares.map((v) => v / total);
  };

  const predict = (p: Point) => {
    const scores = logScores(p);
    return scores.reduce((best, score, k) => (score > scores[best] ? k : best), 0);
  };

  return { priors, means, variances, parts, chances, predict };
}
