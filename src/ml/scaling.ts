import type { Line, Point } from './linearRegression';
import { mean } from './stats';

export type Scaler = {
  /** The points after scaling: x and y each have mean 0 and spread 1. */
  points: Point[];
  /** Turns a line fitted on the scaled points back into a line for the real data. */
  toOriginal(line: Line): Line;
};

function meanAndSpread(values: number[]): { mean: number; sd: number } {
  const centre = mean(values);
  const sd = Math.sqrt(values.reduce((sum, v) => sum + (v - centre) ** 2, 0) / values.length);
  return { mean: centre, sd };
}

/**
 * The two inputs of a classifier brought to mean 0 and spread 1 (training works much better on them).
 * An input that never changes (spread 0) carries no information: it becomes 0 in every row.
 * The centre and the spread are returned too, so a caller can write its weights back in the data's units.
 */
export function standardizeInputs(points: Point[]): { rows: number[][]; centre: [number, number]; spread: [number, number] } {
  const centre: [number, number] = [mean(points.map((p) => p.x)), mean(points.map((p) => p.y))];
  const spread: [number, number] = [
    Math.sqrt(mean(points.map((p) => (p.x - centre[0]) ** 2))),
    Math.sqrt(mean(points.map((p) => (p.y - centre[1]) ** 2))),
  ];
  const rows = points.map((p) => [spread[0] > 0 ? (p.x - centre[0]) / spread[0] : 0, spread[1] > 0 ? (p.y - centre[1]) / spread[1] : 0]);
  return { rows, centre, spread };
}

/** Min-max scaling of one column: the smallest value becomes 0 and the largest becomes 1. */
export function minMaxScale(values: number[]): number[] {
  if (values.length === 0) return [];
  const low = Math.min(...values);
  const range = Math.max(...values) - low;
  return values.map((v) => (range === 0 ? 0 : (v - low) / range)); // a column with no spread carries no information
}

/** Standard scaling of one column: subtract the mean, divide by the spread. The result has mean 0 and spread 1. */
export function standardScale(values: number[]): number[] {
  if (values.length === 0) return [];
  const { mean, sd } = meanAndSpread(values);
  return values.map((v) => (sd === 0 ? 0 : (v - mean) / sd));
}

/**
 * Scales only the input x (mean 0, spread 1) and leaves the answer y alone.
 * This is what "scale the inputs" means. The loss of a line is the same number
 * before and after, so runs with and without scaling can be compared.
 * Returns null when x has no spread.
 */
export function standardizeX(points: Point[]): Scaler | null {
  if (points.length === 0) return null;
  const x = meanAndSpread(points.map((p) => p.x));
  if (!(x.sd > 0) || !Number.isFinite(x.sd)) return null;

  return {
    points: points.map((p) => ({ x: (p.x - x.mean) / x.sd, y: p.y })),
    // scaled line:  y = w * (x - mx)/sx + b   =>   y = (w/sx) * x + (b - (w/sx)*mx)
    toOriginal(line) {
      const w = line.w / x.sd;
      return { w, b: line.b - w * x.mean };
    },
  };
}

/**
 * Standard scaling of both x and y: subtract the mean, divide by the spread (standard deviation).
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
