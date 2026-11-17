import type { Line, Point } from './linearRegression';

export type Scaler = {
  /** The points after scaling: x and y each have mean 0 and spread 1. */
  points: Point[];
  /** Turns a line fitted on the scaled points back into a line for the real data. */
  toOriginal(line: Line): Line;
};

function meanAndSpread(values: number[]): { mean: number; sd: number } {
  const mean = values.reduce((sum, v) => sum + v, 0) / values.length;
  const sd = Math.sqrt(values.reduce((sum, v) => sum + (v - mean) ** 2, 0) / values.length);
  return { mean, sd };
}

/**
 * Standard scaling: subtract the mean, divide by the spread (standard deviation).
 * Returns null when x or y has no spread, because dividing by 0 is not possible.
 */
export function standardize(points: Point[]): Scaler | null {
  if (points.length === 0) return null;
  const x = meanAndSpread(points.map((p) => p.x));
  const y = meanAndSpread(points.map((p) => p.y));
  if (!(x.sd > 0) || !(y.sd > 0)) return null;

  return {
    points: points.map((p) => ({ x: (p.x - x.mean) / x.sd, y: (p.y - y.mean) / y.sd })),
    // scaled line:  (y - my)/sy = w * (x - mx)/sx + b   =>   y = (w*sy/sx) * x + (my + sy*b - (w*sy/sx)*mx)
    toOriginal(line) {
      const w = (line.w * y.sd) / x.sd;
      return { w, b: y.mean + y.sd * line.b - w * x.mean };
    },
  };
}
