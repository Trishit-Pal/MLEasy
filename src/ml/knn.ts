// K-nearest neighbours: a new point gets the group that most of its k closest data points have.
// Tested against scikit-learn's KNeighborsClassifier (tests/ml/knn.test.ts).

import type { Labelled } from './classData';
import type { Point } from './linearRegression';

/** 'euclidean' is the straight-line distance. 'manhattan' (city block) adds the left-right and the up-down difference. */
export type Metric = 'euclidean' | 'manhattan';

export type KnnResult = {
  /** the group with the most votes; a tie goes to the lower group number, as in scikit-learn */
  label: number;
  /** the indexes of the neighbours that were asked, the closest first */
  neighbours: number[];
  /** votes[group]: the number of neighbours of that group, or the sum of 1 ÷ distance when closer neighbours count more */
  votes: number[];
  /** the k that was really used: at least 1 and at most the number of points */
  k: number;
};

export function distance(a: Point, b: Point, metric: Metric): number {
  return metric === 'manhattan' ? Math.abs(a.x - b.x) + Math.abs(a.y - b.y) : Math.hypot(a.x - b.x, a.y - b.y);
}

/** Asks the k data points closest to `p`. Returns null when there are no data points. */
export function knnPredict(points: Labelled[], p: Point, k: number, metric: Metric, weighted: boolean): KnnResult | null {
  if (points.length === 0) return null;
  const used = Math.min(points.length, Math.max(1, Number.isFinite(k) ? Math.round(k) : 1));

  const distances = points.map((point) => distance(point, p, metric));
  const order = points.map((_, index) => index).sort((a, b) => distances[a] - distances[b] || a - b);
  const neighbours = order.slice(0, used);

  const groups = Math.max(...points.map((point) => point.label)) + 1;
  const votes = new Array<number>(groups).fill(0);
  // a neighbour at distance 0 would get an endless weight: then only the neighbours at distance 0 vote, each with 1
  const onTop = weighted ? neighbours.filter((index) => distances[index] === 0) : [];
  for (const index of onTop.length > 0 ? onTop : neighbours) {
    votes[points[index].label] += weighted && onTop.length === 0 ? 1 / distances[index] : 1;
  }

  const label = votes.reduce((best, value, group) => (value > votes[best] ? group : best), 0);
  return { label, neighbours, votes, k: used };
}
