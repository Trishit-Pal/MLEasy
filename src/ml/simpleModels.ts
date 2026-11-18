// Two very small models, used in the first lesson to show what "learning from examples" means:
// a classifier that sorts points by the nearest group centre, and k-means, which finds groups by itself.

import type { Labelled } from './classData';
import type { Point } from './linearRegression';
import { shuffledIndexes } from './split';

export type { Labelled };

function meanOf(points: Point[]): Point {
  return {
    x: points.reduce((sum, p) => sum + p.x, 0) / points.length,
    y: points.reduce((sum, p) => sum + p.y, 0) / points.length,
  };
}

function nearestIndex(p: Point, centres: Point[]): number {
  let best = 0;
  let bestDistance = Infinity;
  centres.forEach((centre, i) => {
    const distance = Math.hypot(p.x - centre.x, p.y - centre.y);
    if (distance < bestDistance) {
      best = i;
      bestDistance = distance;
    }
  });
  return best;
}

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
  return { means, predict: (p) => nearestIndex(p, means) };
}

export type KMeansStep = {
  centres: Point[];
  /** assignments[i] is the number of the group that point i belongs to at this step */
  assignments: number[];
};

const MAX_KMEANS_STEPS = 30;

/**
 * K-means: finds k groups in points that have no labels.
 * It starts with k of the points as centres. Then it repeats two moves:
 * give every point to its closest centre, and move every centre to the middle of its points.
 * Returns every step, so the process can be played back. It stops when no point changes its group.
 */
export function kMeans(points: Point[], k: number, seed: number): KMeansStep[] {
  if (points.length === 0) return [];
  const groupCount = Math.min(points.length, Math.max(1, Math.round(k)));
  let centres = shuffledIndexes(points.length, seed).slice(0, groupCount).map((i) => points[i]);
  let assignments = points.map((p) => nearestIndex(p, centres));
  const steps: KMeansStep[] = [{ centres, assignments }];

  for (let step = 0; step < MAX_KMEANS_STEPS; step++) {
    centres = centres.map((old, group) => {
      const members = points.filter((_, i) => assignments[i] === group);
      return members.length > 0 ? meanOf(members) : old; // a centre that lost all its points stays where it is
    });
    const next = points.map((p) => nearestIndex(p, centres));
    const isSettled = next.every((group, i) => group === assignments[i]);
    assignments = next;
    steps.push({ centres, assignments });
    if (isSettled) break;
  }
  return steps;
}
