// Labelled points (two inputs and a class) for the classification lessons, and the grid behind the coloured regions.

import type { Domain } from '../components/plot/geometry';
import classes from '../data/datasets/classes.json';
import type { Point } from './linearRegression';

export type Labelled = Point & { label: number };

export type ClassDatasetId = 'blobs' | 'overlap' | 'moons' | 'circles' | 'xor' | 'three';
export type ClassDataset = { label: string; points: Labelled[]; classes: number };

/** How many different classes these points have. */
export function classCount(points: Labelled[]): number {
  return new Set(points.map((p) => p.label)).size;
}

// The numbers come from python/datasets/make_datasets.py, so the Python snippets and the graphs use the same data.
export const CLASS_DATASETS = Object.fromEntries(
  Object.entries(classes).map(([id, dataset]) => [id, { ...dataset, classes: classCount(dataset.points) }]),
) as Record<ClassDatasetId, ClassDataset>;

export const REGION_CELLS = 80;

/**
 * The class a model gives at the middle of every cell of the graph: grid[row][column], row 0 at the bottom.
 * A cell where the model has no answer (not a finite number) gets -1, and the graph leaves it clear.
 */
export function regionGrid(predict: (p: Point) => number, xDomain: Domain, yDomain: Domain, cells = REGION_CELLS): number[][] {
  const middle = (index: number, [low, high]: Domain) => low + ((high - low) * (index + 0.5)) / cells;
  return Array.from({ length: cells }, (_, row) =>
    Array.from({ length: cells }, (_, column) => {
      const label = predict({ x: middle(column, xDomain), y: middle(row, yDomain) });
      return Number.isFinite(label) ? label : -1;
    }),
  );
}
