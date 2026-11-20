// DBSCAN: clusters are regions where the points lie densely. Points in thin regions are noise.
// Tested against scikit-learn's DBSCAN (tests/ml/dbscan.test.ts): the same labels and the same core points.

import type { Point } from './linearRegression';

export type PointKind = 'core' | 'border' | 'noise';

export type DbscanResult = {
  /** the cluster of every point; -1 for noise */
  labels: number[];
  kinds: PointKind[];
  clusters: number;
  /** the order in which the points got their cluster: `from` is the core point that reached them (null for the first point of a cluster) */
  order: { point: number; cluster: number; from: number | null }[];
};

const NOISE = -1;
const within = (a: Point, b: Point, eps: number) => Math.hypot(a.x - b.x, a.y - b.y) <= eps;

/** For every point: how many points lie within the radius, counting the point itself. */
export function neighbourCounts(points: Point[], eps: number): number[] {
  return points.map((p) => points.filter((q) => within(p, q, eps)).length);
}

/**
 * @param eps the radius of the neighbourhood of a point
 * @param minPoints a point is a core point when at least this many points (itself included) lie within the radius
 */
export function dbscan(points: Point[], eps: number, minPoints: number): DbscanResult {
  const n = points.length;
  const labels = new Array<number>(n).fill(NOISE);
  const kinds = new Array<PointKind>(n).fill('noise');
  const order: DbscanResult['order'] = [];
  if (!Number.isFinite(eps) || !Number.isFinite(minPoints) || eps < 0) return { labels, kinds, clusters: 0, order };

  const neighbours = points.map((p) => points.map((_, j) => j).filter((j) => within(p, points[j], eps)));
  const isCore = neighbours.map((list) => list.length >= minPoints);

  let clusters = 0;
  for (let start = 0; start < n; start++) {
    if (!isCore[start] || labels[start] !== NOISE) continue;
    // a new cluster grows from this core point: every point within its radius joins, and core points pass it on
    const cluster = clusters++;
    labels[start] = cluster;
    order.push({ point: start, cluster, from: null });
    const queue = [start];
    for (let head = 0; head < queue.length; head++) {
      const current = queue[head];
      for (const next of neighbours[current]) {
        if (labels[next] !== NOISE) continue;
        labels[next] = cluster;
        order.push({ point: next, cluster, from: current });
        if (isCore[next]) queue.push(next);
      }
    }
  }
  for (let i = 0; i < n; i++) kinds[i] = isCore[i] ? 'core' : labels[i] === NOISE ? 'noise' : 'border';
  return { labels, kinds, clusters, order };
}

/**
 * For every point, the distance to its k-th closest other point, sorted from small to big.
 * In this curve, the place where the distances start to climb quickly is a good radius.
 */
export function kDistances(points: Point[], k: number): number[] {
  if (points.length < 2) return [];
  const rank = Math.min(points.length - 1, Math.max(1, Number.isFinite(k) ? Math.round(k) : 1));
  return points
    .map((p, i) => {
      const others = points.filter((_, j) => j !== i).map((q) => Math.hypot(p.x - q.x, p.y - q.y));
      return others.sort((a, b) => a - b)[rank - 1];
    })
    .sort((a, b) => a - b);
}
