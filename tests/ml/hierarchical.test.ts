import { describe, expect, test } from 'vitest';
import { CLUSTER_DATASETS, type ClusterDatasetId } from '../../src/ml/clusterData';
import { agglomerate, cutTree, dendrogramLayout, type Linkage } from '../../src/ml/hierarchical';
import type { Point } from '../../src/ml/linearRegression';
import fixture from '../fixtures/unsupervised.json';

/** Two groupings are the same when they put the same points together, whatever the groups are called. */
function sameGrouping(a: number[], b: number[]): boolean {
  const pairs = new Map<number, number>();
  const used = new Set<number>();
  return a.every((label, i) => {
    if (!pairs.has(label)) {
      if (used.has(b[i])) return false;
      pairs.set(label, b[i]);
      used.add(b[i]);
    }
    return pairs.get(label) === b[i];
  });
}

describe('five points on a line, by hand: 1, 2, 4.5, 8 and 9.2', () => {
  const line: Point[] = [1, 2, 4.5, 8, 9.2].map((x) => ({ x, y: 0 }));

  test('single linkage: the distance between two groups is the distance of their two closest points', () => {
    const merges = agglomerate(line, 'single');
    expect(merges.map((m) => [m.a, m.b, m.size])).toEqual([[0, 1, 2], [3, 4, 2], [2, 5, 3], [6, 7, 5]]);
    expect(merges.map((m) => m.distance)).toEqual([1, expect.closeTo(1.2, 12), 2.5, 3.5]);
  });

  test('complete linkage: the distance of their two farthest points', () => {
    expect(agglomerate(line, 'complete').map((m) => m.distance)).toEqual([1, expect.closeTo(1.2, 12), 3.5, expect.closeTo(8.2, 12)]);
  });

  test('average linkage: the mean of all the distances between a point of one group and a point of the other', () => {
    expect(agglomerate(line, 'average').map((m) => m.distance)).toEqual([1, expect.closeTo(1.2, 12), 3, expect.closeTo(6.1, 12)]);
  });

  test.each(Object.entries(fixture.hierarchicalByHand))('%s linkage: the same merges as SciPy, in the same order and with the same numbering', (linkage, expected) => {
    const merges = agglomerate(line, linkage as Linkage);
    expected.forEach(([a, b, distance, size], i) => {
      expect([merges[i].a, merges[i].b, merges[i].size]).toEqual([a, b, size]);
      expect(merges[i].distance).toBeCloseTo(distance, 9);
    });
  });

  test('cutting the tree: k clusters are what is left before the last k - 1 merges', () => {
    const merges = agglomerate(line, 'single');
    expect(cutTree(merges, 5, 5)).toEqual([0, 1, 2, 3, 4]);
    expect(cutTree(merges, 5, 3)).toEqual([0, 0, 1, 2, 2]);
    expect(cutTree(merges, 5, 2)).toEqual([0, 0, 0, 1, 1]);
    expect(cutTree(merges, 5, 1)).toEqual([0, 0, 0, 0, 0]);
    expect(cutTree(merges, 5, 0)).toEqual([0, 0, 0, 0, 0]); // out of range: brought back
    expect(cutTree(merges, 5, 99)).toEqual([0, 1, 2, 3, 4]);
  });
});

describe('agrees with SciPy on the datasets of the graphs', () => {
  test.each(fixture.hierarchical)('$dataset, $linkage linkage', (expected) => {
    const points = CLUSTER_DATASETS[expected.dataset as ClusterDatasetId].points;
    const merges = agglomerate(points, expected.linkage as Linkage);
    expect(merges).toHaveLength(points.length - 1);
    merges.forEach((merge, i) => expect(merge.distance, `merge ${i}`).toBeCloseTo(expected.distances[i], 8));
    expect(merges.map((m) => m.size).sort((a, b) => a - b)).toEqual([...expected.sizes].sort((a, b) => a - b));
    for (const k of [2, 3, 4]) {
      expect(sameGrouping(cutTree(merges, points.length, k), expected.cuts[String(k) as '2']), `cut into ${k}`).toBe(true);
    }
  });
});

describe('what always holds, and edge cases', () => {
  test('single, complete and average linkage: the merge distances never fall from one merge to the next', () => {
    for (const linkage of ['single', 'complete', 'average', 'ward'] as const) {
      const merges = agglomerate(CLUSTER_DATASETS.rings.points, linkage);
      for (let i = 1; i < merges.length; i++) expect(merges[i].distance).toBeGreaterThanOrEqual(merges[i - 1].distance - 1e-9);
    }
  });

  test('the last merge holds all the points', () => {
    const points = CLUSTER_DATASETS.stretched.points;
    expect(agglomerate(points, 'ward').at(-1)!.size).toBe(points.length);
  });

  test('points at the same place merge first, at a distance of 0, and nothing is NaN', () => {
    const points: Point[] = [{ x: 1, y: 1 }, { x: 5, y: 5 }, { x: 1, y: 1 }, { x: 1, y: 1 }];
    for (const linkage of ['single', 'complete', 'average', 'ward'] as const) {
      const merges = agglomerate(points, linkage);
      expect(merges.slice(0, 2).map((m) => m.distance)).toEqual([0, 0]);
      expect(merges.every((m) => Number.isFinite(m.distance))).toBe(true);
      expect(cutTree(merges, 4, 2)).toEqual([0, 1, 0, 0]);
    }
  });

  test('no points, or one point: no merges', () => {
    expect(agglomerate([], 'single')).toEqual([]);
    expect(agglomerate([{ x: 1, y: 1 }], 'ward')).toEqual([]);
    expect(cutTree([], 1, 3)).toEqual([0]);
    expect(cutTree([], 0, 3)).toEqual([]);
  });
});

describe('the dendrogram', () => {
  const points = CLUSTER_DATASETS.blobs.points;
  const merges = agglomerate(points, 'average');
  const layout = dendrogramLayout(merges, points.length);

  test('every point gets its own place along the bottom, one step apart', () => {
    expect([...layout.leafOrder].sort((a, b) => a - b)).toEqual(points.map((_, i) => i));
    expect(layout.leafOrder.map((leaf) => layout.nodes[leaf].x)).toEqual(points.map((_, i) => i));
    expect(layout.leafOrder.every((leaf) => layout.nodes[leaf].y === 0)).toBe(true);
  });

  test('a merge sits at the height of its distance, in the middle above its two parts', () => {
    merges.forEach((merge, i) => {
      const node = layout.nodes[points.length + i];
      expect(node.y).toBe(merge.distance);
      expect(node.x).toBeCloseTo((layout.nodes[merge.a].x + layout.nodes[merge.b].x) / 2, 12);
    });
  });

  test('no two brackets cross: the leaves under a merge are neighbours along the bottom', () => {
    const leavesUnder = (id: number): number[] => (id < points.length ? [id] : [...leavesUnder(merges[id - points.length].a), ...leavesUnder(merges[id - points.length].b)]);
    merges.forEach((_, i) => {
      const places = leavesUnder(points.length + i).map((leaf) => layout.nodes[leaf].x).sort((a, b) => a - b);
      expect(places[places.length - 1] - places[0]).toBe(places.length - 1);
    });
  });

  test('each merge is drawn as a bracket of four points: up from one part, across, and down to the other', () => {
    const bracket = layout.brackets[0];
    const { a, b, distance } = merges[0];
    expect(bracket).toEqual([
      { x: layout.nodes[a].x, y: layout.nodes[a].y },
      { x: layout.nodes[a].x, y: distance },
      { x: layout.nodes[b].x, y: distance },
      { x: layout.nodes[b].x, y: layout.nodes[b].y },
    ]);
    expect(layout.brackets).toHaveLength(merges.length);
  });

  test('no merges: an empty picture', () => {
    expect(dendrogramLayout([], 0)).toEqual({ leafOrder: [], nodes: [], brackets: [] });
    expect(dendrogramLayout([], 1).leafOrder).toEqual([0]);
  });
});
