// Hierarchical (agglomerative) clustering: every point starts as its own cluster,
// and the two closest clusters are joined again and again until one cluster is left.
// Tested against SciPy's `linkage` and `fcluster` (tests/ml/hierarchical.test.ts).

import type { Point } from './linearRegression';

/** How the distance between two clusters is measured. */
export type Linkage = 'single' | 'complete' | 'average' | 'ward';

/**
 * One join. Clusters are numbered as in SciPy: 0 to n-1 are the single points,
 * and the cluster made by join number i gets the number n + i. `a` is the smaller of the two numbers.
 */
export type Merge = { a: number; b: number; distance: number; size: number };

/** The distance from another cluster k to the new cluster made of i and j, from the old distances (Lance-Williams). */
function joinedDistance(linkage: Linkage, dki: number, dkj: number, dij: number, ni: number, nj: number, nk: number): number {
  switch (linkage) {
    case 'single':
      return Math.min(dki, dkj);
    case 'complete':
      return Math.max(dki, dkj);
    case 'average':
      return (ni * dki + nj * dkj) / (ni + nj);
    case 'ward':
      return Math.sqrt(Math.max(0, ((ni + nk) * dki * dki + (nj + nk) * dkj * dkj - nk * dij * dij) / (ni + nj + nk)));
  }
}

/** All the joins, from the first (the two closest points) to the last (everything in one cluster). */
export function agglomerate(points: Point[], linkage: Linkage): Merge[] {
  const n = points.length;
  if (n < 2) return [];
  const total = 2 * n - 1;
  const distance = Array.from({ length: total }, () => new Float64Array(total));
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      distance[i][j] = distance[j][i] = Math.hypot(points[i].x - points[j].x, points[i].y - points[j].y);
    }
  }
  const size = new Array<number>(total).fill(1);
  let active = points.map((_, index) => index);
  const merges: Merge[] = [];

  for (let step = 0; step < n - 1; step++) {
    // the two closest clusters; of equally close pairs, the first one found
    let a = active[0];
    let b = active[1];
    for (let i = 0; i < active.length; i++) {
      for (let j = i + 1; j < active.length; j++) {
        if (distance[active[i]][active[j]] < distance[a][b]) {
          a = active[i];
          b = active[j];
        }
      }
    }
    const joined = n + step;
    size[joined] = size[a] + size[b];
    for (const k of active) {
      if (k === a || k === b) continue;
      distance[joined][k] = distance[k][joined] = joinedDistance(linkage, distance[k][a], distance[k][b], distance[a][b], size[a], size[b], size[k]);
    }
    merges.push({ a, b, distance: distance[a][b], size: size[joined] });
    active = [...active.filter((k) => k !== a && k !== b), joined];
  }
  return merges;
}

/**
 * The clusters that exist when only k are left: the state before the last k - 1 joins.
 * Returns a label for every point; the labels are numbered in the order in which the points first show them.
 */
export function cutTree(merges: Merge[], n: number, k: number): number[] {
  if (n <= 0) return [];
  const wanted = Math.min(n, Math.max(1, Number.isFinite(k) ? Math.round(k) : 1));
  const owner = Array.from({ length: n }, (_, index) => index); // the cluster number that each point is in
  merges.slice(0, Math.max(0, Math.min(merges.length, n - wanted))).forEach((merge, step) => {
    for (let i = 0; i < n; i++) if (owner[i] === merge.a || owner[i] === merge.b) owner[i] = n + step;
  });
  const names = new Map<number, number>();
  return owner.map((cluster) => {
    if (!names.has(cluster)) names.set(cluster, names.size);
    return names.get(cluster)!;
  });
}

export type DendrogramLayout = {
  /** the points from left to right along the bottom, ordered so that no two brackets cross */
  leafOrder: number[];
  /** a place for every cluster number: points sit at height 0, a join at the height of its distance */
  nodes: Point[];
  /** one bracket for every join: up from one part, across at the height of the join, and down to the other part */
  brackets: Point[][];
};

/** Where to draw the tree of joins (the dendrogram). */
export function dendrogramLayout(merges: Merge[], n: number): DendrogramLayout {
  if (n <= 0) return { leafOrder: [], nodes: [], brackets: [] };
  const leafOrder: number[] = [];
  const visit = (id: number) => {
    if (id < n) leafOrder.push(id);
    else {
      visit(merges[id - n].a);
      visit(merges[id - n].b);
    }
  };
  if (merges.length === n - 1 && n > 1) visit(n + merges.length - 1);
  else for (let i = 0; i < n; i++) leafOrder.push(i);

  const nodes: Point[] = new Array(n + merges.length);
  leafOrder.forEach((leaf, place) => (nodes[leaf] = { x: place, y: 0 }));
  const brackets = merges.map((merge, i) => {
    const left = nodes[merge.a];
    const right = nodes[merge.b];
    nodes[n + i] = { x: (left.x + right.x) / 2, y: merge.distance };
    return [{ x: left.x, y: left.y }, { x: left.x, y: merge.distance }, { x: right.x, y: merge.distance }, { x: right.x, y: right.y }];
  });
  return { leafOrder, nodes, brackets };
}
