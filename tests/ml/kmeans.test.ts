import { describe, expect, test } from 'vitest';
import { CLUSTER_DATASETS, type ClusterDatasetId } from '../../src/ml/clusterData';
import { MAX_KMEANS_MOVES, elbowCurve, inertia, nearestCentre, runKMeans } from '../../src/ml/kmeans';
import type { Point } from '../../src/ml/linearRegression';
import { kMeans } from '../../src/ml/simpleModels';
import fixture from '../fixtures/unsupervised.json';

const BLOBS = CLUSTER_DATASETS.blobs.points;
const last = <T>(items: T[]) => items[items.length - 1];

describe('k-means agrees with scikit-learn from the same starting centres', () => {
  test.each(fixture.kmeans)('$dataset from the points $start', (expected) => {
    const points = CLUSTER_DATASETS[expected.dataset as ClusterDatasetId].points;
    const end = last(runKMeans(points, expected.start.length, { init: expected.start.map((i) => points[i]), seed: 1 }));
    end.centres.forEach((centre, group) => {
      expect(centre.x).toBeCloseTo(expected.centres[group][0], 6);
      expect(centre.y).toBeCloseTo(expected.centres[group][1], 6);
    });
    expect(end.assignments).toEqual(expected.labels);
    expect(end.inertia).toBeCloseTo(expected.inertia, 6);
  });
});

describe('the steps, by hand', () => {
  // four points on a line; the two centres start on the two left points
  const points: Point[] = [1, 2, 9, 10].map((x) => ({ x, y: 0 }));
  const steps = runKMeans(points, 2, { init: [points[0], points[1]], seed: 1 });

  test('first the centres are placed and no point has a group yet', () => {
    expect(steps[0]).toMatchObject({ phase: 'start', centres: [points[0], points[1]], assignments: [-1, -1, -1, -1] });
  });

  test('then "give every point to its closest centre" and "move every centre to the middle of its points" take turns', () => {
    expect(steps.map((step) => step.phase)).toEqual(['start', 'assign', 'move', 'assign', 'move', 'assign']);
    expect(steps[1].assignments).toEqual([0, 1, 1, 1]);
    expect(steps[2].centres).toEqual([{ x: 1, y: 0 }, { x: 7, y: 0 }]);
    expect(steps[3].assignments).toEqual([0, 0, 1, 1]);
    expect(steps[4].centres).toEqual([{ x: 1.5, y: 0 }, { x: 9.5, y: 0 }]);
    expect(steps[5].assignments).toEqual([0, 0, 1, 1]); // nothing changed: finished
  });

  test('the inertia is the sum of the squared distances from every point to its centre', () => {
    expect(steps[1].inertia).toBe(0 + 0 + 49 + 64);
    expect(steps[2].inertia).toBe(0 + 25 + 4 + 9);
    expect(last(steps).inertia).toBe(4 * 0.25);
    expect(inertia(points, [{ x: 1.5, y: 0 }, { x: 9.5, y: 0 }], [0, 0, 1, 1])).toBe(1);
    expect(steps[0].inertia).toBe(steps[1].inertia); // before the first step: counted with the closest centres
  });

  test('a point exactly between two centres goes to the first one', () => {
    expect(nearestCentre({ x: 5, y: 0 }, [{ x: 4, y: 0 }, { x: 6, y: 0 }])).toBe(0);
  });
});

describe('what always holds', () => {
  test('the inertia never rises from one step to the next, on every dataset and for several starts', () => {
    for (const id of Object.keys(CLUSTER_DATASETS) as ClusterDatasetId[]) {
      for (const init of ['random', 'plusplus'] as const) {
        for (const seed of [1, 2, 3]) {
          const steps = runKMeans(CLUSTER_DATASETS[id].points, 4, { init, seed });
          for (let i = 1; i < steps.length; i++) expect(steps[i].inertia, `${id} ${init} ${seed} step ${i}`).toBeLessThanOrEqual(steps[i - 1].inertia + 1e-9);
          expect(last(steps).phase).toBe('assign');
        }
      }
    }
  });

  test('the same seed gives the same run; a random start uses k different points of the data as centres', () => {
    expect(runKMeans(BLOBS, 3, { init: 'random', seed: 5 })).toEqual(runKMeans(BLOBS, 3, { init: 'random', seed: 5 }));
    for (const init of ['random', 'plusplus'] as const) {
      const start = runKMeans(BLOBS, 3, { init, seed: 9 })[0].centres;
      expect(start).toHaveLength(3);
      expect(start.every((centre) => BLOBS.some((p) => p.x === centre.x && p.y === centre.y))).toBe(true);
      expect(new Set(start.map((p) => `${p.x},${p.y}`)).size).toBe(3);
    }
  });

  test('the careful start (k-means++) ends, on average, at least as well as a plain random start', () => {
    const average = (init: 'random' | 'plusplus') => {
      let total = 0;
      for (let seed = 1; seed <= 40; seed++) total += last(runKMeans(BLOBS, 3, { init, seed })).inertia;
      return total / 40;
    };
    expect(average('plusplus')).toBeLessThanOrEqual(average('random'));
    expect(average('plusplus')).toBeLessThan(120); // the best possible is 78.4
  });

  test('the old helper of the first lesson still gives one entry for every "assign" step', () => {
    const steps = runKMeans(BLOBS, 3, { init: 'random', seed: 4 }).filter((step) => step.phase === 'assign');
    expect(kMeans(BLOBS, 3, 4)).toEqual(steps.map(({ centres, assignments }) => ({ centres, assignments })));
  });
});

describe('edge cases', () => {
  test('no points give no steps; k is brought into 1 to the number of points', () => {
    expect(runKMeans([], 3, { init: 'random', seed: 1 })).toEqual([]);
    expect(runKMeans(BLOBS, 0, { init: 'random', seed: 1 })[0].centres).toHaveLength(1);
    expect(runKMeans(BLOBS, 2.6, { init: 'random', seed: 1 })[0].centres).toHaveLength(3);
    expect(runKMeans(BLOBS.slice(0, 2), 5, { init: 'plusplus', seed: 1 })[0].centres).toHaveLength(2);
    expect(runKMeans(BLOBS, NaN, { init: 'random', seed: 1 })[0].centres).toHaveLength(1);
  });

  test('all points at the same place, with more groups than different points: it finishes and nothing is NaN', () => {
    const same: Point[] = Array.from({ length: 6 }, () => ({ x: 3, y: 3 }));
    for (const init of ['random', 'plusplus'] as const) {
      const steps = runKMeans(same, 3, { init, seed: 1 });
      expect(steps.length).toBeLessThan(8);
      const end = last(steps);
      expect(end.inertia).toBe(0);
      expect(end.centres.every((centre) => centre.x === 3 && centre.y === 3)).toBe(true);
      expect(end.assignments).toEqual([0, 0, 0, 0, 0, 0]);
    }
  });

  test('a centre that gets no points stays where it is', () => {
    const points: Point[] = [{ x: 1, y: 1 }, { x: 2, y: 1 }, { x: 1.5, y: 2 }];
    const far = { x: 9, y: 9 };
    const steps = runKMeans(points, 2, { init: [{ x: 1.5, y: 1.3 }, far], seed: 1 });
    expect(last(steps).centres[1]).toEqual(far);
    expect(last(steps).assignments).toEqual([0, 0, 0]);
    expect(Number.isFinite(last(steps).inertia)).toBe(true);
  });

  test('a run is cut off after a fixed number of moves', () => {
    for (const id of ['uneven', 'rings', 'moons'] as const) {
      const moves = runKMeans(CLUSTER_DATASETS[id].points, 6, { init: 'random', seed: 3 }).filter((step) => step.phase === 'move').length;
      expect(moves).toBeLessThanOrEqual(MAX_KMEANS_MOVES);
    }
  });

  test('given centres that are not numbers are replaced by a random start', () => {
    const steps = runKMeans(BLOBS, 2, { init: [{ x: NaN, y: 1 }, { x: 2, y: 2 }], seed: 1 });
    expect(steps[0].centres.every((centre) => Number.isFinite(centre.x) && Number.isFinite(centre.y))).toBe(true);
  });
});

describe('the elbow curve', () => {
  const curve = elbowCurve(BLOBS, 6, 1);

  test('one number for every k from 1 to 6; for k = 1 it is the spread around the single mean', () => {
    expect(curve).toHaveLength(6);
    expect(curve[0]).toBeCloseTo(fixture.kmeans.find((c) => c.start.length === 1)!.inertia, 6);
  });

  test('more groups never give more inertia, and three round groups show a bend at k = 3', () => {
    for (let k = 1; k < curve.length; k++) expect(curve[k]).toBeLessThanOrEqual(curve[k - 1] + 1e-9);
    expect(curve[2]).toBeCloseTo(78.37, 1);
    expect(curve[1] - curve[2]).toBeGreaterThan(5 * (curve[2] - curve[3]));
  });

  test('kMax is limited by the number of points; no points give an empty curve', () => {
    expect(elbowCurve(BLOBS.slice(0, 3), 6, 1)).toHaveLength(3);
    expect(elbowCurve([], 6, 1)).toEqual([]);
  });
});
