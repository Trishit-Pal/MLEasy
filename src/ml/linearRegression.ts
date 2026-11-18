// Linear regression with one input: the line  prediction = w * x + b.
// This is the maths behind the graphs. It is tested against scikit-learn (tests/ml/).

export type Point = { x: number; y: number };
export type Line = { w: number; b: number };
export type DataProblem = 'empty' | 'one-point' | 'same-x' | null;

/**
 * Training stops when the loss climbs above DIVERGE_FACTOR x (starting loss + 1).
 * With a sensible learning rate the loss never rises above where it started,
 * so a loss this far above the start means the model is blowing up.
 */
export const DIVERGE_FACTOR = 100;

/**
 * True when a run ended with a bigger loss than it started with.
 * Downhill steps of a sensible size never do that, so it means the steps are too big,
 * even if the loss has not yet passed the hard limit above.
 */
export function endedWorse(losses: number[]): boolean {
  const start = losses[0];
  const end = losses[losses.length - 1];
  return end > start * (1 + 1e-9) + 1e-12; // the small slack ignores rounding noise
}

/** Says why a line cannot be fitted to these points, or null when it can. */
export function dataProblem(points: Point[]): DataProblem {
  if (points.length === 0) return 'empty';
  if (points.length === 1) return 'one-point';
  if (points.every((p) => p.x === points[0].x)) return 'same-x';
  return null;
}

/** Mean squared error: the average of (prediction - answer) squared. */
export function mse(points: Point[], line: Line): number {
  let total = 0;
  for (const p of points) total += (line.w * p.x + line.b - p.y) ** 2;
  return total / points.length;
}

/** How the loss changes when w or b grows a little. Points uphill. */
export function gradient(points: Point[], line: Line): { dw: number; db: number } {
  let sumErrorTimesX = 0;
  let sumError = 0;
  for (const p of points) {
    const error = line.w * p.x + line.b - p.y;
    sumErrorTimesX += error * p.x;
    sumError += error;
  }
  return { dw: (2 / points.length) * sumErrorTimesX, db: (2 / points.length) * sumError };
}

/** The best line, found directly with the least-squares formula. */
export function fitExact(points: Point[]): Line | null {
  if (dataProblem(points) !== null) return null;
  const n = points.length;
  const meanX = points.reduce((sum, p) => sum + p.x, 0) / n;
  const meanY = points.reduce((sum, p) => sum + p.y, 0) / n;
  let sxy = 0;
  let sxx = 0;
  for (const p of points) {
    sxy += (p.x - meanX) * (p.y - meanY);
    sxx += (p.x - meanX) ** 2;
  }
  const w = sxy / sxx;
  return { w, b: meanY - w * meanX };
}

export type GdRun = {
  /** history[0] is the starting line; then one line per step taken. */
  history: Line[];
  /** losses[i] is the loss of history[i]. */
  losses: number[];
  /** true when the steps were too big: training was stopped, or it ended worse than it started. */
  diverged: boolean;
};

/**
 * Gradient descent: start at a line, then step downhill `steps` times.
 * Stops early (diverged = true) when a step gives a number that is not finite
 * or a loss far above the starting loss (see DIVERGE_FACTOR). The bad step is
 * never stored, so everything in the result is safe to draw.
 */
export function runGradientDescent(
  points: Point[],
  opts: { learningRate: number; steps: number; start?: Line },
): GdRun {
  let line = opts.start ?? { w: 0, b: 0 };
  const history: Line[] = [line];
  const losses: number[] = [mse(points, line)];
  const lossLimit = DIVERGE_FACTOR * (losses[0] + 1);

  for (let step = 0; step < opts.steps; step++) {
    const g = gradient(points, line);
    const next = { w: line.w - opts.learningRate * g.dw, b: line.b - opts.learningRate * g.db };
    const loss = mse(points, next);
    // "!(loss <= limit)" is also true when the loss is NaN
    if (!Number.isFinite(next.w) || !Number.isFinite(next.b) || !(loss <= lossLimit)) {
      return { history, losses, diverged: true };
    }
    line = next;
    history.push(line);
    losses.push(loss);
  }
  return { history, losses, diverged: endedWorse(losses) };
}

/** Loss at every (w, b) pair on a grid: z[i][j] is the loss at b = bValues[i], w = wValues[j]. */
export function lossGrid(points: Point[], wValues: number[], bValues: number[]): number[][] {
  return bValues.map((b) => wValues.map((w) => mse(points, { w, b })));
}
