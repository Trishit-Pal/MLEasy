import { describe, expect, test } from 'vitest';
import { CLASS_DATASETS, type Labelled } from '../../src/ml/classData';
import { knnPredict, type Metric } from '../../src/ml/knn';
import fixture from '../fixtures/classification.json';

const SMALL: Labelled[] = [
  { x: 0, y: 0, label: 0 },
  { x: 1, y: 0, label: 0 },
  { x: 0, y: 1, label: 0 },
  { x: 5, y: 5, label: 1 },
  { x: 6, y: 5, label: 1 },
];

describe('k-nearest neighbours on five points', () => {
  test('with k = 1 a new point gets the group of the single closest point', () => {
    expect(knnPredict(SMALL, { x: 0.2, y: 0.1 }, 1, 'euclidean', false)!.label).toBe(0);
    expect(knnPredict(SMALL, { x: 5.4, y: 5 }, 1, 'euclidean', false)!.label).toBe(1);
  });

  test('the neighbours are the k closest points, the closest first, and every one gives one vote', () => {
    const result = knnPredict(SMALL, { x: 0.9, y: 0.1 }, 3, 'euclidean', false)!;
    expect(result.neighbours).toEqual([1, 0, 2]);
    expect(result.votes).toEqual([3, 0]);
    expect(result.label).toBe(0);
    expect(result.k).toBe(3);
  });

  test('a far majority can outvote the near points when k is large', () => {
    // close to the two points of group 1, but k = 5 asks all five points, and group 0 has three of them
    const result = knnPredict(SMALL, { x: 5.5, y: 5 }, 5, 'euclidean', false)!;
    expect(result.votes).toEqual([3, 2]);
    expect(result.label).toBe(0);
  });

  test('"closer neighbours count more" turns that around: a vote is worth 1 ÷ distance', () => {
    const result = knnPredict(SMALL, { x: 5.5, y: 5 }, 5, 'euclidean', true)!;
    expect(result.votes[1]).toBeCloseTo(1 / 0.5 + 1 / 0.5, 9);
    expect(result.votes[1]).toBeGreaterThan(result.votes[0]);
    expect(result.label).toBe(1);
  });

  test('a k larger than the number of points uses all the points, and says which k it used', () => {
    const result = knnPredict(SMALL, { x: 3, y: 3 }, 99, 'euclidean', false)!;
    expect(result.k).toBe(5);
    expect(result.neighbours).toHaveLength(5);
    expect(knnPredict(SMALL, { x: 3, y: 3 }, 0, 'euclidean', false)!.k).toBe(1);
    expect(knnPredict(SMALL, { x: 3, y: 3 }, 2.6, 'euclidean', false)!.k).toBe(3);
  });

  test('a tie in the vote goes to the group with the lower number, as in scikit-learn', () => {
    const tied = [{ x: 0, y: 0, label: 1 }, { x: 2, y: 0, label: 0 }, { x: 0, y: 2, label: 1 }, { x: 2, y: 2, label: 0 }];
    const result = knnPredict(tied, { x: 1, y: 1 }, 4, 'euclidean', false)!;
    expect(result.votes).toEqual([2, 2]);
    expect(result.label).toBe(0);
  });

  test('city-block distance adds the two differences; straight-line distance is the direct way', () => {
    const points = [{ x: 3, y: 0, label: 0 }, { x: 2, y: 2, label: 1 }];
    // straight line: 3 against 2.83 -> the second point is closer.  city block: 3 against 4 -> the first point is closer.
    expect(knnPredict(points, { x: 0, y: 0 }, 1, 'euclidean', false)!.label).toBe(1);
    expect(knnPredict(points, { x: 0, y: 0 }, 1, 'manhattan', false)!.label).toBe(0);
  });

  test('a new point exactly on a data point: with weighting on, that point decides alone, and nothing divides by 0', () => {
    const result = knnPredict(SMALL, { x: 5, y: 5 }, 5, 'euclidean', true)!;
    expect(result.label).toBe(1);
    expect(result.votes.every(Number.isFinite)).toBe(true);
    expect(result.votes).toEqual([0, 1]);
  });

  test('no points at all gives no answer', () => {
    expect(knnPredict([], { x: 1, y: 1 }, 3, 'euclidean', false)).toBeNull();
  });
});

describe('agreement with scikit-learn on a 20 x 20 grid', () => {
  const axis = fixture.knn.gridAxis;
  const cases: [keyof typeof fixture.knn.moons, number, Metric, boolean][] = [
    ['k1', 1, 'euclidean', false],
    ['k5', 5, 'euclidean', false],
    ['k15', 15, 'euclidean', false],
    ['k5_manhattan', 5, 'manhattan', false],
    ['k5_weighted', 5, 'euclidean', true],
  ];

  for (const dataset of ['moons', 'three'] as const) {
    test.each(cases)(`${dataset}: %s gives the same group at every grid point`, (name, k, metric, weighted) => {
      const points = CLASS_DATASETS[dataset].points;
      const ours = axis.flatMap((y) => axis.map((x) => knnPredict(points, { x, y }, k, metric, weighted)!.label));
      const theirs = fixture.knn[dataset][name];
      const different = ours.filter((label, i) => label !== theirs[i]).length;
      expect(different).toBe(0);
    });
  }
});
