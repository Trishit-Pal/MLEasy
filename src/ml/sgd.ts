// Stochastic and mini-batch gradient descent for the line  prediction = w * x + b.
// Each update looks at only a few points (a "batch") instead of all of them.

import { DIVERGE_FACTOR, gradient, mse, type GdRun, type Line, type Point } from './linearRegression';
import { mulberry32 } from './rng';

/** A new random order of 0..n-1 (Fisher-Yates shuffle). */
function shuffledOrder(n: number, rand: () => number): number[] {
  const order = Array.from({ length: n }, (_, i) => i);
  for (let i = n - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [order[i], order[j]] = [order[j], order[i]];
  }
  return order;
}

/**
 * Runs `updates` updates. Every pass over the data (an "epoch") first shuffles the points,
 * then takes them batch by batch. The stored loss is always the loss on ALL the points,
 * so runs with different batch sizes can be compared.
 * A batch size of n (or more) is plain gradient descent.
 */
export function runSgd(
  points: Point[],
  opts: { learningRate: number; updates: number; batchSize: number; seed: number },
): GdRun {
  let line: Line = { w: 0, b: 0 };
  const history: Line[] = [line];
  const n = points.length;
  if (n === 0) return { history, losses: [0], diverged: false };

  const losses: number[] = [mse(points, line)];
  const lossLimit = DIVERGE_FACTOR * (losses[0] + 1);
  const batchSize = Math.min(n, Math.max(1, Math.round(opts.batchSize)));
  const usesAllPoints = batchSize === n;

  let epoch = 0;
  let order = usesAllPoints ? [] : shuffledOrder(n, mulberry32(opts.seed));
  let cursor = 0;

  for (let update = 0; update < opts.updates; update++) {
    let batch = points;
    if (!usesAllPoints) {
      if (cursor >= n) {
        epoch++;
        order = shuffledOrder(n, mulberry32(opts.seed + epoch));
        cursor = 0;
      }
      batch = order.slice(cursor, cursor + batchSize).map((i) => points[i]);
      cursor += batchSize;
    }

    const g = gradient(batch, line);
    const next = { w: line.w - opts.learningRate * g.dw, b: line.b - opts.learningRate * g.db };
    const loss = mse(points, next);
    if (!Number.isFinite(next.w) || !Number.isFinite(next.b) || !(loss <= lossLimit)) {
      return { history, losses, diverged: true };
    }
    line = next;
    history.push(line);
    losses.push(loss);
  }
  return { history, losses, diverged: false };
}
