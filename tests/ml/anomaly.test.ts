import { describe, expect, test } from 'vitest';
import { averagePathLength, buildIsolationForest, distancesInSpreads, isolationPath, isolationScore, pathLength, type IsoNode } from '../../src/ml/anomaly';
import { CLUSTER_DATASETS, type ClusterDatasetId } from '../../src/ml/clusterData';
import type { Point } from '../../src/ml/linearRegression';
import fixture from '../fixtures/unsupervised.json';

const OUTLIERS = CLUSTER_DATASETS.withOutliers.points;
const TRUTH = CLUSTER_DATASETS.withOutliers.truth;
/** The numbers of the points, from the highest score to the lowest. */
const ranking = (scores: number[]) => scores.map((score, i) => [score, i]).sort((a, b) => b[0] - a[0]).map(([, i]) => i);

/** Spearman's rank correlation: 1 when two lists put the points in the same order. */
function rankCorrelation(a: number[], b: number[]): number {
  const ranks = (values: number[]) => {
    const order = values.map((v, i) => [v, i]).sort((x, y) => x[0] - y[0]);
    const result = new Array<number>(values.length);
    order.forEach(([, i], rank) => (result[i] = rank));
    return result;
  };
  const [ra, rb] = [ranks(a), ranks(b)];
  const mean = (a.length - 1) / 2;
  const top = ra.reduce((sum, r, i) => sum + (r - mean) * (rb[i] - mean), 0);
  const bottom = ra.reduce((sum, r) => sum + (r - mean) ** 2, 0);
  return top / bottom;
}

describe('the distance from the mean, measured in spreads', () => {
  // five points whose spread is 1 along both inputs, with no tilt
  const square: Point[] = [{ x: 0, y: 0 }, { x: 2, y: 0 }, { x: 0, y: 2 }, { x: 2, y: 2 }, { x: 1, y: 1 }];

  test('by hand: the middle point has distance 0, a corner √2, and a place 2 to the right of the mean has distance 2', () => {
    const { scores, scoreAt } = distancesInSpreads(square);
    expect(scores[4]).toBeCloseTo(0, 9);
    expect(scores[0]).toBeCloseTo(Math.SQRT2, 6);
    expect(scoreAt({ x: 3, y: 1 })).toBeCloseTo(2, 6);
  });

  test('the unit of an input does not matter: stretching one input by 1,000 leaves the distances as they were', () => {
    const stretched = OUTLIERS.map((p) => ({ x: p.x * 1000, y: p.y }));
    const before = distancesInSpreads(OUTLIERS).scores;
    distancesInSpreads(stretched).scores.forEach((score, i) => expect(score).toBeCloseTo(before[i], 5));
  });

  test.each(fixture.anomaly)('agrees with NumPy on $dataset', (expected) => {
    const { scores } = distancesInSpreads(CLUSTER_DATASETS[expected.dataset as ClusterDatasetId].points);
    scores.forEach((score, i) => expect(score).toBeCloseTo(expected.distanceInSpreads[i], 6));
  });

  test('no spread at all, or too few points: every distance is 0 and nothing is NaN', () => {
    const same: Point[] = Array.from({ length: 4 }, () => ({ x: 2, y: 2 }));
    expect(distancesInSpreads(same).scores).toEqual([0, 0, 0, 0]);
    expect(distancesInSpreads(same).scoreAt({ x: 9, y: 9 })).toBe(0);
    expect(distancesInSpreads([{ x: 1, y: 1 }]).scores).toEqual([0]);
    expect(distancesInSpreads([]).scores).toEqual([]);
    const onLine = distancesInSpreads([{ x: 0, y: 0 }, { x: 1, y: 1 }, { x: 2, y: 2 }, { x: 5, y: 5 }]);
    expect(onLine.scores.every(Number.isFinite)).toBe(true);
    expect(Number.isFinite(onLine.scoreAt({ x: 3, y: 0 }))).toBe(true);
  });
});

describe('the isolation forest', () => {
  const forest = buildIsolationForest(OUTLIERS, { trees: 100, sampleSize: 64, seed: 1 });
  const scores = OUTLIERS.map((p) => isolationScore(forest, p));

  test('the usual number of cuts for a group of n points: 0 for 1, 1 for 2, about 10.24 for 256', () => {
    expect(averagePathLength(1)).toBe(0);
    expect(averagePathLength(2)).toBe(1);
    expect(averagePathLength(256)).toBeCloseTo(10.2448, 3);
    expect(averagePathLength(0)).toBe(0);
  });

  test('every score lies between 0 and 1', () => {
    expect(scores.every((score) => score > 0 && score < 1)).toBe(true);
  });

  test('the seven planted points that lie far outside are the seven strangest points', () => {
    const farOutside = TRUTH.map((t, i) => (t === -1 ? i : -1)).filter((i) => i >= 0 && i !== 78); // number 78 lies between the two groups
    expect(ranking(scores).slice(0, 7).sort((a, b) => a - b)).toEqual(farOutside);
  });

  test('the planted point between the two groups is NOT among the eight strangest: it is not far from the middle of the data', () => {
    expect(ranking(scores).indexOf(78)).toBeGreaterThanOrEqual(8);
    expect(ranking(distancesInSpreads(OUTLIERS).scores).indexOf(78)).toBeGreaterThan(70);
  });

  test.each(fixture.anomaly.filter((c) => c.dataset !== 'moons'))('orders the points of $dataset much like scikit-learn does', (expected) => {
    const points = CLUSTER_DATASETS[expected.dataset as ClusterDatasetId].points;
    const ours = buildIsolationForest(points, { trees: 200, sampleSize: 64, seed: 3 });
    expect(rankCorrelation(points.map((p) => isolationScore(ours, p)), expected.isolationScore)).toBeGreaterThan(0.8);
  });

  test('a point far away from everything gets a higher score than any point of the data', () => {
    expect(isolationScore(forest, { x: 30, y: -20 })).toBeGreaterThanOrEqual(Math.max(...scores));
  });

  test('a strange point is cut off after fewer cuts than a point in the middle of a group', () => {
    const average = (p: Point) => forest.trees.reduce((sum, tree) => sum + pathLength(tree, p), 0) / forest.trees.length;
    expect(average(OUTLIERS[72])).toBeLessThan(average(OUTLIERS[0]) - 2);
  });

  test('the cuts on the way of a point are the questions of the tree that it passes', () => {
    const tree = forest.trees[0];
    const cuts = isolationPath(tree, OUTLIERS[72]);
    let node: IsoNode = tree;
    for (const cut of cuts) {
      expect(node.kind).toBe('split');
      if (node.kind !== 'split') break;
      expect(cut.feature).toBe(node.feature);
      expect(cut.value).toBe(node.value);
      const value = cut.feature === 0 ? OUTLIERS[72].x : OUTLIERS[72].y;
      expect(cut.goesLow).toBe(value < node.value);
      node = cut.goesLow ? node.low : node.high;
    }
    expect(node.kind).toBe('leaf');
    expect(pathLength(tree, OUTLIERS[72])).toBeCloseTo(cuts.length + averagePathLength(node.kind === 'leaf' ? node.size : 0), 12);
  });

  test('the same seed gives the same forest; another seed gives another one', () => {
    const again = buildIsolationForest(OUTLIERS, { trees: 100, sampleSize: 64, seed: 1 });
    expect(again).toEqual(forest);
    expect(buildIsolationForest(OUTLIERS, { trees: 100, sampleSize: 64, seed: 2 })).not.toEqual(forest);
  });

  test('no tree is deeper than the limit, which keeps normal points from being cut for ever', () => {
    const depth = (node: IsoNode): number => (node.kind === 'leaf' ? 0 : 1 + Math.max(depth(node.low), depth(node.high)));
    for (const tree of forest.trees) expect(depth(tree)).toBeLessThanOrEqual(Math.ceil(Math.log2(64)));
  });

  test('settings out of range are brought back; identical points and empty data do not loop or give NaN', () => {
    expect(buildIsolationForest(OUTLIERS, { trees: 0, sampleSize: 64, seed: 1 }).trees).toHaveLength(1);
    expect(buildIsolationForest(OUTLIERS, { trees: 9999, sampleSize: 64, seed: 1 }).trees).toHaveLength(200);
    expect(buildIsolationForest(OUTLIERS, { trees: 5, sampleSize: 9999, seed: 1 }).sampleSize).toBe(OUTLIERS.length);
    expect(buildIsolationForest(OUTLIERS, { trees: 5, sampleSize: NaN, seed: 1 }).sampleSize).toBeGreaterThan(1);
    const same: Point[] = Array.from({ length: 10 }, () => ({ x: 4, y: 4 }));
    const flat = buildIsolationForest(same, { trees: 10, sampleSize: 8, seed: 1 });
    expect(Number.isFinite(isolationScore(flat, { x: 4, y: 4 }))).toBe(true);
    const none = buildIsolationForest([], { trees: 10, sampleSize: 8, seed: 1 });
    expect(none.trees).toEqual([]);
    expect(isolationScore(none, { x: 1, y: 1 })).toBe(0);
  });
});
