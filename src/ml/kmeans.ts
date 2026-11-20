// K-means: finds k groups in points that have no labels.
// It repeats two moves: give every point to its closest centre, and move every centre to the middle of its points.
// Every step is returned, so the page can play the process back.
// Tested against scikit-learn's KMeans from the same starting centres (tests/ml/kmeans.test.ts).

import type { Point } from './linearRegression';
import { mulberry32 } from './rng';
import { shuffledIndexes } from './split';

export const MAX_KMEANS_MOVES = 30;
/** For the elbow curve, k-means is started this many times for every k and the best run counts. */
const ELBOW_STARTS = 8;

export type KMeansStep = {
  /** 'start': the centres are placed, no point has a group yet. Then 'assign' and 'move' take turns. */
  phase: 'start' | 'assign' | 'move';
  centres: Point[];
  /** assignments[i] is the group of point i; -1 before the first 'assign' */
  assignments: number[];
  /** the sum of the squared distances from every point to the centre of its group */
  inertia: number;
};

/** How the first centres are chosen: k random points, the careful k-means++ way, or centres that are given. */
export type KMeansInit = 'random' | 'plusplus' | Point[];

const squaredDistance = (a: Point, b: Point) => (a.x - b.x) ** 2 + (a.y - b.y) ** 2;

/** The number of the closest centre. A point exactly between two centres goes to the first of them. */
export function nearestCentre(p: Point, centres: Point[]): number {
  let best = 0;
  let bestDistance = Infinity;
  centres.forEach((centre, i) => {
    const distance = squaredDistance(p, centre);
    if (distance < bestDistance) {
      best = i;
      bestDistance = distance;
    }
  });
  return best;
}

export function meanOf(points: Point[]): Point {
  return {
    x: points.reduce((sum, p) => sum + p.x, 0) / points.length,
    y: points.reduce((sum, p) => sum + p.y, 0) / points.length,
  };
}

export function inertia(points: Point[], centres: Point[], assignments: number[]): number {
  return points.reduce((sum, p, i) => sum + squaredDistance(p, centres[assignments[i]]), 0);
}

/**
 * k-means++: the first centre is a random point. Every further centre is a point drawn with a chance that grows
 * with the squared distance to the closest centre so far, so the centres start far apart.
 */
export function plusPlusStart(points: Point[], k: number, seed: number): Point[] {
  const rand = mulberry32(seed);
  const chosen = [Math.floor(rand() * points.length)];
  while (chosen.length < k) {
    const centres = chosen.map((i) => points[i]);
    const weights = points.map((p) => squaredDistance(p, centres[nearestCentre(p, centres)]));
    const total = weights.reduce((sum, w) => sum + w, 0);
    let pick = points.findIndex((_, i) => !chosen.includes(i)); // used when all the points left lie on a centre
    if (total > 0) {
      let target = rand() * total;
      for (let i = 0; i < points.length; i++) {
        target -= weights[i];
        if (target < 0 && weights[i] > 0) {
          pick = i;
          break;
        }
      }
    }
    chosen.push(pick);
  }
  return chosen.map((i) => points[i]);
}

function startCentres(points: Point[], k: number, init: KMeansInit, seed: number): Point[] {
  if (Array.isArray(init)) {
    const given = init.slice(0, k);
    if (given.length > 0 && given.every((p) => Number.isFinite(p.x) && Number.isFinite(p.y))) return given;
    init = 'random';
  }
  if (init === 'plusplus') return plusPlusStart(points, k, seed);
  return shuffledIndexes(points.length, seed).slice(0, k).map((i) => points[i]);
}

/** Runs k-means and returns every step. It stops when an 'assign' step changes no point, or after a fixed number of moves. */
export function runKMeans(points: Point[], k: number, options: { init: KMeansInit; seed: number }): KMeansStep[] {
  if (points.length === 0) return [];
  const groupCount = Math.min(points.length, Math.max(1, Number.isFinite(k) ? Math.round(k) : 1));
  let centres = startCentres(points, groupCount, options.init, options.seed);
  let assignments = points.map((p) => nearestCentre(p, centres));
  const steps: KMeansStep[] = [
    { phase: 'start', centres, assignments: points.map(() => -1), inertia: inertia(points, centres, assignments) },
    { phase: 'assign', centres, assignments, inertia: inertia(points, centres, assignments) },
  ];

  for (let move = 0; move < MAX_KMEANS_MOVES; move++) {
    centres = centres.map((old, group) => {
      const members = points.filter((_, i) => assignments[i] === group);
      return members.length > 0 ? meanOf(members) : old; // a centre that lost all its points stays where it is
    });
    steps.push({ phase: 'move', centres, assignments, inertia: inertia(points, centres, assignments) });

    const next = points.map((p) => nearestCentre(p, centres));
    const isSettled = next.every((group, i) => group === assignments[i]);
    assignments = next;
    steps.push({ phase: 'assign', centres, assignments, inertia: inertia(points, centres, assignments) });
    if (isSettled) break;
  }
  return steps;
}

/**
 * The inertia at the end of k-means for k = 1, 2, … up to kMax: the curve in which one looks for the "elbow".
 * For every k the best of several careful starts counts. More groups can never need more inertia, so a run that
 * ended worse than a smaller k (an unlucky start) is replaced by that smaller value.
 */
export function elbowCurve(points: Point[], kMax: number, seed: number): number[] {
  const curve: number[] = [];
  for (let k = 1; k <= Math.min(points.length, Math.max(0, Math.round(kMax))); k++) {
    let best = Infinity;
    for (let start = 0; start < ELBOW_STARTS; start++) {
      const steps = runKMeans(points, k, { init: 'plusplus', seed: seed + start });
      best = Math.min(best, steps[steps.length - 1].inertia);
    }
    curve.push(Math.min(best, curve[k - 2] ?? Infinity));
  }
  return curve;
}
