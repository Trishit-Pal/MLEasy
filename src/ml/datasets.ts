import hoursScore from '../data/datasets/hours-score.json';
import type { Point } from './linearRegression';
import { gaussian, mulberry32 } from './rng';

/** The fixed dataset used by the Python code on the page (made by python/datasets/make_datasets.py). */
export const HOURS_SCORE: Point[] = hoursScore;

export type GeneratorId = 'line' | 'outlier' | 'curve' | 'no-pattern';

const X_MIN = 0.5;
const X_MAX = 5;
const TRUE_INTERCEPT = 10;
const TRUE_SLOPE = 8;
/** The outlier sits at least this far above the line, even when noise is 0. */
const MIN_OUTLIER_LIFT = 40;

/**
 * Makes n points with x between 0.5 and 5. `noise` is how far points scatter
 * up and down. The same (id, n, noise, seed) always gives the same points.
 */
export function generate(id: GeneratorId, n: number, noise: number, seed: number): Point[] {
  const rand = mulberry32(seed);
  const points: Point[] = [];
  for (let i = 0; i < n; i++) {
    const x = X_MIN + (X_MAX - X_MIN) * rand();
    const scatter = noise * gaussian(rand);
    points.push({ x, y: trueValue(id, x, rand) + scatter });
  }

  if (id === 'outlier' && points.length > 0) {
    // lift the left-most point far above the line, so it visibly tilts the fit
    const leftMost = points.reduce((best, p) => (p.x < best.x ? p : best));
    leftMost.y = TRUE_INTERCEPT + TRUE_SLOPE * leftMost.x + Math.max(8 * noise, MIN_OUTLIER_LIFT);
  }
  return points;
}

function trueValue(id: GeneratorId, x: number, rand: () => number): number {
  switch (id) {
    case 'line':
    case 'outlier':
      return TRUE_INTERCEPT + TRUE_SLOPE * x;
    case 'curve':
      return 10 + 3 * x * x;
    case 'no-pattern':
      return 30 + 8 * gaussian(rand); // y does not depend on x at all
  }
}
