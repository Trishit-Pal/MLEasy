import { describe, expect, test } from 'vitest';
import { CLUSTER_DATASETS, clusterLook, type ClusterDatasetId } from '../../src/ml/clusterData';
import {
  INITIAL_CLUSTER_DATA,
  clusterDomainsOf,
  clusterPointsOf,
  isCsvScaled,
  reduceClusterData,
  type ClusterDataAction,
  type ClusterDataState,
} from '../../src/playgrounds/clusterDataState';

function after(...actions: ClusterDataAction[]): ClusterDataState {
  return actions.reduce((state, action) => reduceClusterData(state, action), INITIAL_CLUSTER_DATA);
}
const IDS = Object.keys(CLUSTER_DATASETS) as ClusterDatasetId[];

describe('the built-in datasets without labels', () => {
  test('seven datasets, each with a name, 80 to 110 points inside the graph, and a hidden truth for every point', () => {
    expect(IDS).toEqual(['blobs', 'uneven', 'moons', 'rings', 'stretched', 'withOutliers', 'stripes']);
    for (const id of IDS) {
      const { label, points, truth } = CLUSTER_DATASETS[id];
      expect(label.length).toBeGreaterThan(5);
      expect(points.length).toBeGreaterThanOrEqual(80);
      expect(points.length).toBeLessThanOrEqual(110);
      expect(truth).toHaveLength(points.length);
      expect(points.every((p) => p.x >= 1 && p.x <= 9 && p.y >= 1 && p.y <= 9)).toBe(true);
    }
    expect(CLUSTER_DATASETS.withOutliers.truth.filter((t) => t === -1)).toHaveLength(8);
  });

  test('every cluster number has its own colour and shape; noise (-1) is a grey cross', () => {
    const looks = [0, 1, 2, 3, 4, 5].map(clusterLook);
    expect(new Set(looks.map((look) => look.series)).size).toBe(6);
    expect(new Set(looks.map((look) => look.shape)).size).toBeGreaterThanOrEqual(4);
    expect(new Set(looks.map((look) => `${look.series}-${look.shape}`)).size).toBe(6);
    expect(clusterLook(-1)).toEqual({ series: undefined, shape: 'cross' });
    expect(clusterLook(7)).toEqual(clusterLook(1)); // more clusters than looks: start again
    expect(clusterLook(NaN)).toEqual(clusterLook(-1));
  });
});

describe('the data row for points without labels', () => {
  test('starts on the three round groups, on axes from 0 to 10', () => {
    expect(INITIAL_CLUSTER_DATA.dataset).toBe('blobs');
    expect(clusterPointsOf(INITIAL_CLUSTER_DATA)).toEqual(CLUSTER_DATASETS.blobs.points);
    expect(clusterDomainsOf(INITIAL_CLUSTER_DATA)).toEqual({ xDomain: [0, 10], yDomain: [0, 10] });
  });

  test('a clicked point is added at the end and kept inside the graph', () => {
    const state = after({ type: 'addPoint', p: { x: 4, y: 5 } }, { type: 'addPoint', p: { x: 99, y: -3 } });
    const points = clusterPointsOf(state);
    expect(points).toHaveLength(92);
    expect(points[90]).toEqual({ x: 4, y: 5 });
    expect(points[91]).toEqual({ x: 10, y: 0 });
  });

  test('a built-in point and a clicked point can both be dragged; a wrong index changes nothing', () => {
    const state = after({ type: 'addPoint', p: { x: 4, y: 5 } }, { type: 'movePoint', index: 0, p: { x: 2, y: 2 } }, { type: 'movePoint', index: 90, p: { x: 6, y: 6 } });
    const points = clusterPointsOf(state);
    expect(points[0]).toEqual({ x: 2, y: 2 });
    expect(points[90]).toEqual({ x: 6, y: 6 });
    expect(CLUSTER_DATASETS.blobs.points[0]).not.toEqual({ x: 2, y: 2 }); // the built-in data itself is not changed
    expect(reduceClusterData(state, { type: 'movePoint', index: 91, p: { x: 1, y: 1 } })).toBe(state);
    expect(reduceClusterData(state, { type: 'movePoint', index: -1, p: { x: 1, y: 1 } })).toBe(state);
    expect(reduceClusterData(state, { type: 'movePoint', index: 0.5, p: { x: 1, y: 1 } })).toBe(state);
  });

  test('points that are not numbers are refused', () => {
    expect(after({ type: 'addPoint', p: { x: NaN, y: 1 } })).toBe(INITIAL_CLUSTER_DATA);
    expect(after({ type: 'movePoint', index: 0, p: { x: 1, y: Infinity } })).toBe(INITIAL_CLUSTER_DATA);
  });

  test('no more points than the cap', () => {
    let state = INITIAL_CLUSTER_DATA;
    for (let i = 0; i < 30; i++) state = reduceClusterData(state, { type: 'addPoint', p: { x: 5, y: i / 3 } }, 100);
    expect(clusterPointsOf(state)).toHaveLength(100);
  });

  test('choosing another dataset drops the clicked and dragged points', () => {
    const state = after({ type: 'addPoint', p: { x: 4, y: 5 } }, { type: 'movePoint', index: 0, p: { x: 2, y: 2 } }, { type: 'setDataset', dataset: 'moons' });
    expect(clusterPointsOf(state)).toEqual(CLUSTER_DATASETS.moons.points);
  });
});

describe('an uploaded file', () => {
  const file = { points: [{ x: 100, y: 0.001 }, { x: 300, y: 0.003 }, { x: 200, y: 0.002 }], names: ['income', 'rate'] as [string, string] };

  test('both columns are stretched into the graph (1 to 9), because the methods here work with distances', () => {
    const state = after({ type: 'setCsv', csv: file });
    expect(isCsvScaled(state)).toBe(true);
    const points = clusterPointsOf(state);
    expect(points[0].x).toBeCloseTo(1, 12);
    expect(points[1].x).toBeCloseTo(9, 12);
    expect(points[2].x).toBeCloseTo(5, 12);
    expect(points[0].y).toBeCloseTo(1, 12);
    expect(points[1].y).toBeCloseTo(9, 12);
    expect(state.csv?.names).toEqual(['income', 'rate']);
    expect(clusterDomainsOf(state)).toEqual({ xDomain: [0, 10], yDomain: [0, 10] });
  });

  test('a column where every number is the same is put in the middle, not divided by zero', () => {
    const state = after({ type: 'setCsv', csv: { points: [{ x: 7, y: 1 }, { x: 7, y: 2 }], names: ['a', 'b'] } });
    expect(clusterPointsOf(state).map((p) => p.x)).toEqual([5, 5]);
    expect(clusterPointsOf(state).every((p) => Number.isFinite(p.x) && Number.isFinite(p.y))).toBe(true);
  });

  test('a long file is thinned out evenly over its whole length, not cut off after the first rows', () => {
    const long = { points: Array.from({ length: 1000 }, (_, i) => ({ x: i, y: i % 7 })), names: ['a', 'b'] as [string, string] };
    const points = clusterPointsOf(reduceClusterData(INITIAL_CLUSTER_DATA, { type: 'setCsv', csv: long }, 200));
    expect(points).toHaveLength(200);
    expect(points[199].x).toBeGreaterThan(8.9); // the last kept row comes from the end of the file
  });

  test('removing the file brings back the built-in data; so does choosing a dataset', () => {
    const withFile = after({ type: 'setCsv', csv: file }, { type: 'addPoint', p: { x: 5, y: 5 } });
    expect(clusterPointsOf(withFile)).toHaveLength(4);
    expect(clusterPointsOf(reduceClusterData(withFile, { type: 'clearCsv' }))).toEqual(CLUSTER_DATASETS.blobs.points);
    expect(isCsvScaled(reduceClusterData(withFile, { type: 'clearCsv' }))).toBe(false);
    expect(clusterPointsOf(reduceClusterData(withFile, { type: 'setDataset', dataset: 'rings' }))).toEqual(CLUSTER_DATASETS.rings.points);
    expect(reduceClusterData(withFile, { type: 'setCsv', csv: null })).toEqual(INITIAL_CLUSTER_DATA);
  });
});

describe('six clusters differ by shape, not only by colour', () => {
  test('the six looks have six different shapes, and none of them is the cross of "no cluster"', () => {
    const shapes = [0, 1, 2, 3, 4, 5].map((label) => clusterLook(label).shape);
    expect(new Set(shapes).size).toBe(6);
    expect(shapes).not.toContain('cross');
    expect(clusterLook(-1).shape).toBe('cross');
  });
});
