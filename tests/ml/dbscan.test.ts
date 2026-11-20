import { describe, expect, test } from 'vitest';
import { CLUSTER_DATASETS, type ClusterDatasetId } from '../../src/ml/clusterData';
import { dbscan, kDistances, neighbourCounts } from '../../src/ml/dbscan';
import type { Point } from '../../src/ml/linearRegression';
import fixture from '../fixtures/unsupervised.json';

describe('DBSCAN agrees with scikit-learn: the same cluster for every point and the same core points', () => {
  test.each(fixture.dbscan)('$dataset, radius $eps, at least $minPoints points', (expected) => {
    const points = CLUSTER_DATASETS[expected.dataset as ClusterDatasetId].points;
    const result = dbscan(points, expected.eps, expected.minPoints);
    expect(result.labels).toEqual(expected.labels);
    expect(result.kinds.map((kind, i) => (kind === 'core' ? i : -1)).filter((i) => i >= 0)).toEqual(expected.core);
    expect(result.clusters).toBe(Math.max(-1, ...expected.labels) + 1);
  });
});

describe('by hand: seven points on a line, radius 1.2, at least 3 points', () => {
  // 1, 2, 3 and 4 lie close together; 4.9 hangs on the edge; 8 and 20 are far away
  const points: Point[] = [1, 2, 3, 4, 4.9, 8, 20].map((x) => ({ x, y: 0 }));
  const result = dbscan(points, 1.2, 3);

  test('a point counts itself: how many points lie within the radius of each point', () => {
    expect(neighbourCounts(points, 1.2)).toEqual([2, 3, 3, 3, 2, 1, 1]);
  });

  test('a core point has enough points around it; a border point is not core but lies within the radius of a core point; the rest is noise', () => {
    expect(result.kinds).toEqual(['border', 'core', 'core', 'core', 'border', 'noise', 'noise']);
  });

  test('core points within reach of each other form one cluster, and their border points join it', () => {
    expect(result.labels).toEqual([0, 0, 0, 0, 0, -1, -1]);
    expect(result.clusters).toBe(1);
  });

  test('the order in which the points were visited starts at the first core point and spreads from core point to core point', () => {
    expect(result.order[0]).toEqual({ point: 1, cluster: 0, from: null });
    expect(result.order.map((step) => step.point).sort((a, b) => a - b)).toEqual([0, 1, 2, 3, 4]);
    for (const step of result.order.slice(1)) expect(result.kinds[step.from!]).toBe('core');
  });
});

describe('both ends of the settings, and edge cases', () => {
  const points = CLUSTER_DATASETS.moons.points;

  test('a radius of 0, or more points asked for than exist: everything is noise', () => {
    for (const result of [dbscan(points, 0, 4), dbscan(points, 0.6, points.length + 1)]) {
      expect(result.labels.every((label) => label === -1)).toBe(true);
      expect(result.kinds.every((kind) => kind === 'noise')).toBe(true);
      expect(result.clusters).toBe(0);
      expect(result.order).toEqual([]);
    }
  });

  test('a huge radius: one cluster with every point as a core point', () => {
    const result = dbscan(points, 100, 4);
    expect(result.labels.every((label) => label === 0)).toBe(true);
    expect(result.kinds.every((kind) => kind === 'core')).toBe(true);
  });

  test('with "at least 1 point" every point is a core point, so nothing is noise', () => {
    expect(dbscan(points, 0.1, 1).kinds.every((kind) => kind === 'core')).toBe(true);
  });

  test('a border point within reach of two clusters goes to the cluster that was found first', () => {
    // two tight groups of three, and one point exactly between them that has only two points in its own radius
    const two: Point[] = [{ x: 0, y: 0 }, { x: 0.5, y: 0 }, { x: 1, y: 0 }, { x: 2, y: 0 }, { x: 3, y: 0 }, { x: 3.5, y: 0 }, { x: 4, y: 0 }];
    const result = dbscan(two, 1, 4);
    expect(result.kinds[3]).toBe('border');
    expect(result.labels).toEqual([0, 0, 0, 0, 1, 1, 1]);
  });

  test('points at the same place count as neighbours of each other; settings that are not numbers give noise only', () => {
    const same: Point[] = Array.from({ length: 5 }, () => ({ x: 2, y: 2 }));
    expect(dbscan(same, 0.5, 5).labels).toEqual([0, 0, 0, 0, 0]);
    expect(dbscan(same, NaN, 3).labels).toEqual([-1, -1, -1, -1, -1]);
    expect(dbscan(same, 0.5, NaN).labels).toEqual([-1, -1, -1, -1, -1]);
    expect(dbscan([], 1, 3)).toEqual({ labels: [], kinds: [], clusters: 0, order: [] });
  });
});

describe('the distance to the k-th neighbour, to choose the radius', () => {
  const line: Point[] = [1, 2, 3, 4, 4.9, 8, 20].map((x) => ({ x, y: 0 }));

  test('for every point the distance to its k-th closest other point, sorted from small to big', () => {
    // second closest other point: 1→3 (2), 2→3 or 1 (1), 3→(1), 4→(1), 4.9→3 (1.9), 8→4 (4), 20→4.9 (15.1)
    const distances = kDistances(line, 2);
    expect(distances).toHaveLength(7);
    [1, 1, 1, 1.9, 2, 4, 15.1].forEach((value, i) => expect(distances[i]).toBeCloseTo(value, 12));
  });

  test('k is brought into 1 … number of other points; fewer than two points give an empty list', () => {
    expect(kDistances(line, 0)).toEqual(kDistances(line, 1));
    expect(kDistances(line, 99)).toEqual(kDistances(line, 6));
    expect(kDistances([{ x: 1, y: 1 }], 3)).toEqual([]);
    expect(kDistances([], 3)).toEqual([]);
  });
});
