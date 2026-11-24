// Two very small models, used in the first lesson to show what "learning from examples" means:
// a classifier that sorts points by the nearest group centre, and k-means, which finds groups by itself.

import type { Labelled } from './classData';
import type { Point } from './linearRegression';
import { meanOf, nearestCentre, runKMeans } from './kmeans';

export type { Labelled };

export type NearestMean = {
  /** the centre of each group: means[label] */
  means: Point[];
  /** the group whose centre is closest to p */
  predict(p: Point): number;
};

/**
 * Learns the centre of each labelled group. A new point then gets the label of the closest centre.
 * Needs at least two groups, and no group may be empty: otherwise there is nothing to choose between.
 */
export function nearestMean(points: Labelled[]): NearestMean | null {
  const groupCount = Math.max(-1, ...points.map((p) => p.label)) + 1;
  if (groupCount < 2) return null;
  const groups = Array.from({ length: groupCount }, (_, label) => points.filter((p) => p.label === label));
  if (groups.some((group) => group.length === 0)) return null;

  const means = groups.map(meanOf);
  return { means, predict: (p) => nearestCentre(p, means) };
}

export type FirstLessonStep = {
  centres: Point[];
  /** assignments[i] is the number of the group that point i belongs to at this step */
  assignments: number[];
};

/**
 * K-means in its shortest form, for the first lesson: k of the points are the first centres, and every entry
 * is the state after "give every point to its closest centre". The k-means lesson shows the steps in between
 * (see kmeans.ts, which does the work).
 */
export function kMeans(points: Point[], k: number, seed: number): FirstLessonStep[] {
  return runKMeans(points, k, { init: 'random', seed })
    .filter((step) => step.phase === 'assign')
    .map(({ centres, assignments }) => ({ centres, assignments }));
}
