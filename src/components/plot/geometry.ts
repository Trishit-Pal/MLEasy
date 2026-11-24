// Small pure helpers for the 2D graph. No drawing here, so they are easy to test.

import type { Line, Point } from '../../ml/linearRegression';

export type Domain = [number, number];

/** An axis range that covers the values, with some empty space on both sides. */
export function paddedDomain(values: number[], padFraction = 0.1): Domain {
  const finite = values.filter(Number.isFinite);
  if (finite.length === 0) return [0, 1];
  const min = Math.min(...finite);
  const max = Math.max(...finite);
  if (min === max) return [min - 1, max + 1];
  const pad = (max - min) * padFraction;
  return [min - pad, max + pad];
}

/** Keeps a value inside the range. Used so a dragged point can never leave the graph. */
export function clamp(value: number, [low, high]: readonly [number, number]): number {
  if (Number.isNaN(value)) return low;
  return Math.min(high, Math.max(low, value));
}

/** A setting from a slider or a typed number: kept inside its range, or the fallback when it is not a finite number. */
export function clampOr(value: number, range: readonly [number, number], fallback: number): number {
  return Number.isFinite(value) ? clamp(value, range) : fallback;
}

/** A whole-number setting (a depth, a count): kept inside its range and rounded, or the fallback when it is not a finite number. */
export function wholeOr(value: number, range: readonly [number, number], fallback: number): number {
  return Number.isFinite(value) ? Math.round(clamp(value, range)) : fallback;
}

/** `count` evenly spaced values from `low` to `high`, both included. */
export function linspace(low: number, high: number, count: number): number[] {
  // ponytail: count 1 gives [NaN] (0 / 0), as the copies this replaced did; no caller asks for fewer than 2
  return Array.from({ length: count }, (_, i) => low + ((high - low) * i) / (count - 1));
}

/**
 * Which point a press at `target` grabs: the nearest one within `reach`, or null.
 * Points and target are in screen pixels. Grab areas are big (for fingers) and can overlap,
 * so the nearest point must win, not whichever was drawn last.
 */
export function nearestPointIndex(points: Point[], target: Point, reach: number): number | null {
  let best: number | null = null;
  let bestDistance = reach;
  points.forEach((p, i) => {
    const distance = Math.hypot(p.x - target.x, p.y - target.y);
    if (distance <= bestDistance) {
      best = i;
      bestDistance = distance;
    }
  });
  return best;
}

/** The two end points of the part of the line y = w*x + b that lies inside the box, or null if none does. */
export function clipLineToBox(line: Line, [x0, x1]: Domain, [y0, y1]: Domain): [Point, Point] | null {
  if (!Number.isFinite(line.w) || !Number.isFinite(line.b)) return null;

  let low = x0;
  let high = x1;
  if (line.w === 0) {
    if (line.b < y0 || line.b > y1) return null;
  } else {
    // the x values where the line crosses the bottom and the top of the box
    const xAtBottom = (y0 - line.b) / line.w;
    const xAtTop = (y1 - line.b) / line.w;
    low = Math.max(x0, Math.min(xAtBottom, xAtTop));
    high = Math.min(x1, Math.max(xAtBottom, xAtTop));
    if (!(low < high)) return null;
  }
  const at = (x: number): Point => ({ x: x + 0, y: line.w * x + line.b + 0 }); // "+ 0" turns -0 into 0
  return [at(low), at(high)];
}

/**
 * The two end points of the part of the line a·x + b·y + c = 0 that lies inside the box, or null if none does.
 * Unlike y = w·x + b, this form can also describe a vertical line. Used for decision boundaries and margins.
 */
export function clipImplicitLine(a: number, b: number, c: number, xDomain: Domain, yDomain: Domain): [Point, Point] | null {
  if (![a, b, c].every(Number.isFinite) || (a === 0 && b === 0)) return null;
  if (Math.abs(b) >= Math.abs(a)) return clipLineToBox({ w: -a / b, b: -c / b }, xDomain, yDomain);

  // a steep line: solve for x instead (x = w·y + b), clip with the axes swapped, and swap back
  const ends = clipLineToBox({ w: -b / a, b: -c / a }, yDomain, xDomain);
  return ends && [{ x: ends[0].y, y: ends[0].x }, { x: ends[1].y, y: ends[1].x }];
}
