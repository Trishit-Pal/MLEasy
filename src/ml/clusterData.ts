// Points without labels (two inputs only) for the unsupervised lessons, and how a cluster number is drawn.

import type { PointShape } from '../components/plot/Plot2D';
import clusters from '../data/datasets/clusters.json';
import type { Point } from './linearRegression';

export type ClusterDatasetId = 'blobs' | 'uneven' | 'moons' | 'rings' | 'stretched' | 'withOutliers' | 'stripes';
export type ClusterDataset = {
  label: string;
  points: Point[];
  /** the group each point was made from (-1 = a planted outlier). Never given to a model: only for tests and for judging a picture. */
  truth: number[];
};

// The numbers come from python/datasets/make_datasets.py, so the Python snippets and the graphs use the same data.
export const CLUSTER_DATASETS = clusters as Record<ClusterDatasetId, ClusterDataset>;

/** The label of a point that belongs to no cluster (DBSCAN calls it noise). */
export const NOISE = -1;
export const MAX_CLUSTERS = 6;

const SHAPES: PointShape[] = ['circle', 'square', 'triangle', 'diamond', 'triangle-down', 'star'];

/**
 * The colour number and the marker shape for a cluster. Clusters differ by shape as well as by colour.
 * A point without a cluster is a cross in the plain point colour.
 */
export function clusterLook(label: number): { series: number | undefined; shape: PointShape } {
  if (!Number.isInteger(label) || label < 0) return { series: undefined, shape: 'cross' };
  const index = label % MAX_CLUSTERS;
  return { series: index, shape: SHAPES[index] };
}
