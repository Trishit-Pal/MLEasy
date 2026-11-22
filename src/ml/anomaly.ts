// Two ways to give every point a "strangeness" score, without labels:
//   1. how far it lies from the mean, measured in spreads (the Mahalanobis distance);
//   2. how quickly random cuts separate it from all the other points (the isolation forest).
// Tested against NumPy and scikit-learn's IsolationForest (tests/ml/anomaly.test.ts).

import type { Point } from './linearRegression';
import { mulberry32 } from './rng';

// ---------- 1. Distance from the mean in spreads ----------

/**
 * Fits one bell to the points (mean and covariance) and measures how many spreads each point lies from the mean,
 * taking the shape of the cloud into account. Returns the score of every point and a function for any other place.
 */
export function distancesInSpreads(points: Point[]): { scores: number[]; scoreAt(p: Point): number } {
  const n = points.length;
  const flat = { scores: points.map(() => 0), scoreAt: () => 0 };
  if (n < 2) return flat;
  const mean = { x: points.reduce((sum, p) => sum + p.x, 0) / n, y: points.reduce((sum, p) => sum + p.y, 0) / n };
  let xx = 0;
  let xy = 0;
  let yy = 0;
  for (const p of points) {
    xx += (p.x - mean.x) ** 2;
    xy += (p.x - mean.x) * (p.y - mean.y);
    yy += (p.y - mean.y) ** 2;
  }
  [xx, xy, yy] = [xx / (n - 1), xy / (n - 1), yy / (n - 1)];
  const det = xx * yy - xy * xy;
  // no spread in some direction (all points on one line or at one place): the distance cannot be measured
  if (!(det > 1e-12 * Math.max(1e-300, xx * yy))) return flat;
  const scoreAt = (p: Point) => {
    const dx = p.x - mean.x;
    const dy = p.y - mean.y;
    return Math.sqrt(Math.max(0, (yy * dx * dx - 2 * xy * dx * dy + xx * dy * dy) / det));
  };
  return { scores: points.map(scoreAt), scoreAt };
}

// ---------- 2. Isolation forest ----------

export type IsoNode =
  | { kind: 'leaf'; size: number }
  /** points with a smaller value of the input go to `low`, the others to `high` */
  | { kind: 'split'; feature: 0 | 1; value: number; low: IsoNode; high: IsoNode };

export type IsolationForest = { trees: IsoNode[]; sampleSize: number };

export const MAX_ISOLATION_TREES = 200;
const DEFAULT_SAMPLE = 64;
const EULER = 0.5772156649;

/** The usual number of cuts needed to separate one point from a group of `size` points (the paper's c(n)). */
export function averagePathLength(size: number): number {
  if (size <= 1) return 0;
  if (size === 2) return 1;
  return 2 * (Math.log(size - 1) + EULER) - (2 * (size - 1)) / size;
}

function growTree(points: Point[], depth: number, limit: number, rand: () => number): IsoNode {
  if (points.length <= 1 || depth >= limit) return { kind: 'leaf', size: points.length };
  const feature: 0 | 1 = rand() < 0.5 ? 0 : 1;
  const values = points.map((p) => (feature === 0 ? p.x : p.y));
  const low = Math.min(...values);
  const high = Math.max(...values);
  if (low === high) {
    // nothing to cut along this input; try the other one, and stop if that is flat too
    const other: 0 | 1 = feature === 0 ? 1 : 0;
    const otherValues = points.map((p) => (other === 0 ? p.x : p.y));
    if (Math.min(...otherValues) === Math.max(...otherValues)) return { kind: 'leaf', size: points.length };
    return cut(points, other, Math.min(...otherValues), Math.max(...otherValues), depth, limit, rand);
  }
  return cut(points, feature, low, high, depth, limit, rand);
}

function cut(points: Point[], feature: 0 | 1, low: number, high: number, depth: number, limit: number, rand: () => number): IsoNode {
  const value = low + rand() * (high - low); // a random place between the smallest and the biggest value
  const pick = (p: Point) => (feature === 0 ? p.x : p.y);
  return {
    kind: 'split',
    feature,
    value,
    low: growTree(points.filter((p) => pick(p) < value), depth + 1, limit, rand),
    high: growTree(points.filter((p) => pick(p) >= value), depth + 1, limit, rand),
  };
}

/** Builds trees of random cuts. Each tree sees a random sample of the points and stops at a depth of log2(sample size). */
export function buildIsolationForest(points: Point[], options: { trees: number; sampleSize: number; seed: number }): IsolationForest {
  if (points.length === 0) return { trees: [], sampleSize: 0 };
  const count = Math.min(MAX_ISOLATION_TREES, Math.max(1, Number.isFinite(options.trees) ? Math.round(options.trees) : 1));
  const wanted = Number.isFinite(options.sampleSize) ? Math.round(options.sampleSize) : DEFAULT_SAMPLE;
  const sampleSize = Math.min(points.length, Math.max(2, wanted));
  const limit = Math.ceil(Math.log2(Math.max(2, sampleSize)));
  const rand = mulberry32(options.seed);
  const trees: IsoNode[] = [];
  for (let t = 0; t < count; t++) {
    // a random sample without putting back: shuffle the first `sampleSize` places
    const order = points.map((_, i) => i);
    for (let i = 0; i < sampleSize; i++) {
      const j = i + Math.floor(rand() * (order.length - i));
      [order[i], order[j]] = [order[j], order[i]];
    }
    trees.push(growTree(order.slice(0, sampleSize).map((i) => points[i]), 0, limit, rand));
  }
  return { trees, sampleSize };
}

/** The cuts that the point passes on its way down one tree. */
export function isolationPath(tree: IsoNode, p: Point): { feature: 0 | 1; value: number; goesLow: boolean }[] {
  const cuts: { feature: 0 | 1; value: number; goesLow: boolean }[] = [];
  let node = tree;
  while (node.kind === 'split') {
    const goesLow = (node.feature === 0 ? p.x : p.y) < node.value;
    cuts.push({ feature: node.feature, value: node.value, goesLow });
    node = goesLow ? node.low : node.high;
  }
  return cuts;
}

/** How many points of the tree's sample lie in the last box that the cuts leave around the point (1 = it is alone). */
export function pointsLeftInBox(tree: IsoNode, p: Point): number {
  let node = tree;
  while (node.kind === 'split') node = (node.feature === 0 ? p.x : p.y) < node.value ? node.low : node.high;
  return node.size;
}

/** The number of cuts until the point is alone in one tree. If the tree stopped early, the usual rest is added. */
export function pathLength(tree: IsoNode, p: Point): number {
  let node = tree;
  let depth = 0;
  while (node.kind === 'split') {
    node = (node.feature === 0 ? p.x : p.y) < node.value ? node.low : node.high;
    depth++;
  }
  return depth + averagePathLength(node.size);
}

/** The score of the paper: 2 to the power of minus (mean number of cuts ÷ usual number of cuts). Near 1 = strange, below 0.5 = normal. */
export function isolationScore(forest: IsolationForest, p: Point): number {
  if (forest.trees.length === 0) return 0;
  const mean = forest.trees.reduce((sum, tree) => sum + pathLength(tree, p), 0) / forest.trees.length;
  const usual = averagePathLength(forest.sampleSize);
  return usual > 0 ? 2 ** (-mean / usual) : 0;
}
