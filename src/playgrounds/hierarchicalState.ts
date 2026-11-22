// State and drawing data for the hierarchical clustering lesson: the joins played back one by one,
// the points coloured by their cluster, and the tree of joins (the dendrogram) with the cut line.

import type { Domain } from '../components/plot/geometry';
import type { PlaygroundMessage } from '../components/plot/PlaygroundFrame';
import type { PlotPath, PlotPoint } from '../components/plot/Plot2D';
import { MAX_CLUSTERS, clusterLook } from '../ml/clusterData';
import { agglomerate, dendrogramLayout, type Linkage, type Merge } from '../ml/hierarchical';
import { INITIAL_CLUSTER_DATA, clusterDomainsOf, clusterPointsOf, reduceClusterData, type ClusterDataAction, type ClusterDataState } from './clusterDataState';

export const POINT_CAP = 120;
/** The slider offers 1 to 10 clusters; the playback can show any number, up to "every point alone". */
export const K_SLIDER_RANGE: Domain = [1, 10];
const LINKAGES: Linkage[] = ['single', 'complete', 'average', 'ward'];
/** The colour number for joins that are still to come, and for the cut line. */
const PLAIN_SERIES = 5;

export type State = {
  data: ClusterDataState;
  linkage: Linkage;
  /** how many clusters are left; the view brings it into 1 … number of points */
  clusters: number;
};

export type Action =
  | { type: 'reset' }
  | { type: 'data'; action: ClusterDataAction }
  | { type: 'setLinkage'; linkage: Linkage }
  | { type: 'setClusters'; clusters: number }
  /** the playback counts joins: step 0 = every point alone */
  | { type: 'setStep'; step: number };

export const INITIAL: State = { data: INITIAL_CLUSTER_DATA, linkage: 'average', clusters: 3 };

export function reduce(state: State, action: Action): State {
  switch (action.type) {
    case 'reset':
      return INITIAL;
    case 'data':
      return { ...state, data: reduceClusterData(state.data, action.action, POINT_CAP) };
    case 'setLinkage':
      return { ...state, linkage: LINKAGES.includes(action.linkage) ? action.linkage : state.linkage };
    case 'setClusters':
      return Number.isFinite(action.clusters) ? { ...state, clusters: Math.max(1, Math.round(action.clusters)) } : state;
    case 'setStep': {
      if (!Number.isFinite(action.step)) return state;
      const count = clusterPointsOf(state.data).length;
      return { ...state, clusters: Math.max(1, count - Math.max(0, Math.round(action.step))) };
    }
  }
}

/** All the joins for the current data and linkage. It does not depend on where the tree is cut. */
export function computeMerges(state: State): Merge[] {
  return agglomerate(clusterPointsOf(state.data), state.linkage);
}

export type View = {
  points: PlotPoint[];
  pointCount: number;
  xDomain: Domain;
  yDomain: Domain;
  /** how many clusters are left, and how many joins were made to get there */
  clusters: number;
  step: number;
  lastStep: number;
  stepText: string;
  /** the sizes of the clusters, biggest first (at most 8 are listed) */
  sizes: number[];
  /** the distance of the last join made, and of the join that would come next */
  lastDistance: number | null;
  nextDistance: number | null;
  /** the tree of joins: one bracket for every join, and the cut line */
  dendrogram: PlotPath[];
  dendrogramTop: number;
  message: PlaygroundMessage | null;
};

export function view(state: State, merges: Merge[] = computeMerges(state)): View {
  const data = clusterPointsOf(state.data);
  const n = data.length;
  const clusters = Math.max(Math.min(1, n), Math.min(n, state.clusters));
  const step = n - clusters;
  const { clusterOf, sizeOf, slotOf } = clustersAfter(merges, n, step);

  // the smaller of the two parts that the last join put together carries a ring
  const ringed = new Set<number>();
  if (step > 0) {
    const last = merges[step - 1];
    const members = (id: number) => (id < n ? [id] : data.map((_, i) => i).filter((i) => leafIsUnder(merges, n, id, i)));
    const [partA, partB] = [members(last.a), members(last.b)];
    for (const i of partA.length <= partB.length ? partA : partB) ringed.add(i);
  }

  const layout = dendrogramLayout(merges, n);
  const top = Math.max(1e-9, ...merges.map((merge) => merge.distance)) * 1.08;
  const lastDistance = step > 0 ? merges[step - 1].distance : null;
  const nextDistance = step < merges.length ? merges[step].distance : null;
  const dendrogram: PlotPath[] = layout.brackets.map((bracket, i) => {
    const isDone = i < step;
    const slot = isDone ? slotOf.get(clusterOf[firstLeaf(merges, n, n + i)]) : undefined;
    // the bracket of the last join is always drawn thick, so that every step of the playback can be seen
    return { id: `join-${i}`, points: bracket, series: slot ?? PLAIN_SERIES, label: '', thin: !isDone || (slot === undefined && i !== step - 1) };
  });
  if (merges.length > 0) {
    const height = ((lastDistance ?? 0) + (nextDistance ?? top)) / 2;
    dendrogram.push({
      id: 'cut',
      points: [{ x: -1, y: height }, { x: n, y: height }],
      series: 4,
      label: `The cut: ${clusters} ${clusters === 1 ? 'cluster' : 'clusters'} below this line`,
    });
  }

  let stepText = 'Every point is its own cluster. No join has been made.';
  if (step > 0 && lastDistance !== null) stepText = `The two closest clusters were joined (distance ${Math.round(lastDistance * 100) / 100}).`;
  if (step > 0 && step === merges.length) stepText = 'All the points are in one cluster.';

  const { xDomain, yDomain } = clusterDomainsOf(state.data);
  return {
    points: data.map((p, i): PlotPoint => {
      const slot = slotOf.get(clusterOf[i]);
      return slot === undefined ? { x: p.x, y: p.y, shape: 'circle', ring: ringed.has(i) } : { x: p.x, y: p.y, ...clusterLook(slot), ring: ringed.has(i) };
    }),
    pointCount: n,
    xDomain,
    yDomain,
    clusters,
    step,
    lastStep: merges.length,
    stepText,
    sizes: [...sizeOf.values()].sort((a, b) => b - a).slice(0, 8),
    lastDistance,
    nextDistance,
    dendrogram,
    dendrogramTop: top,
    message: n < 2 ? { tone: 'info', text: 'The method needs at least two points.' } : null,
  };
}

/**
 * The clusters after `step` joins (numbered as in the list of joins: a point alone has its own number, join i makes
 * cluster n + i), and which of them carry a colour: all of them when there are few, else the six biggest that hold
 * two or more points. The colours are handed out join by join, so a cluster keeps its colour for as long as it has
 * one, and a joined cluster takes over the colour of its bigger part.
 */
function clustersAfter(merges: Merge[], n: number, step: number): { clusterOf: number[]; sizeOf: Map<number, number>; slotOf: Map<number, number> } {
  const clusterOf = Array.from({ length: n }, (_, i) => i);
  const sizeOf = new Map<number, number>(clusterOf.map((id) => [id, 1]));
  const slotOf = new Map<number, number>();
  const dealColours = () => {
    const showAll = sizeOf.size <= MAX_CLUSTERS;
    const chosen = [...sizeOf.entries()]
      .filter(([, size]) => size >= 2 || showAll)
      .sort((a, b) => b[1] - a[1] || Number(slotOf.has(b[0])) - Number(slotOf.has(a[0])) || a[0] - b[0])
      .slice(0, MAX_CLUSTERS)
      .map(([id]) => id);
    for (const id of [...slotOf.keys()]) if (!chosen.includes(id)) slotOf.delete(id);
    const taken = new Set(slotOf.values());
    for (const id of chosen) {
      if (slotOf.has(id)) continue;
      let slot = 0;
      while (taken.has(slot)) slot++;
      slotOf.set(id, slot);
      taken.add(slot);
    }
  };
  dealColours();
  for (let s = 0; s < Math.min(step, merges.length); s++) {
    const { a, b } = merges[s];
    const id = n + s;
    const [sizeA, sizeB] = [sizeOf.get(a) ?? 0, sizeOf.get(b) ?? 0];
    const inherited = sizeA >= sizeB ? (slotOf.get(a) ?? slotOf.get(b)) : (slotOf.get(b) ?? slotOf.get(a));
    for (const old of [a, b]) {
      sizeOf.delete(old);
      slotOf.delete(old);
    }
    sizeOf.set(id, sizeA + sizeB);
    if (inherited !== undefined) slotOf.set(id, inherited);
    for (let i = 0; i < n; i++) if (clusterOf[i] === a || clusterOf[i] === b) clusterOf[i] = id;
    dealColours();
  }
  return { clusterOf, sizeOf, slotOf };
}

/** One of the points inside a cluster (to find the cluster's colour). */
function firstLeaf(merges: Merge[], n: number, id: number): number {
  let current = id;
  while (current >= n) current = merges[current - n].a;
  return current;
}

/** Is the point `leaf` inside the cluster with this number? */
function leafIsUnder(merges: Merge[], n: number, id: number, leaf: number): boolean {
  if (id < n) return id === leaf;
  const merge = merges[id - n];
  return leafIsUnder(merges, n, merge.a, leaf) || leafIsUnder(merges, n, merge.b, leaf);
}
