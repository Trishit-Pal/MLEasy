// Stochastic and mini-batch gradient descent for the line  prediction = w * x + b.
// Each update looks at only a few points (a "batch") instead of all of them.

import { DIVERGE_FACTOR, endedWorse, gradient, mse, type GdRun, type Line, type Point } from './linearRegression';
import { shuffledIndexes } from './split';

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
  let order = usesAllPoints ? [] : shuffledIndexes(n, opts.seed);
  let cursor = 0;

  for (let update = 0; update < opts.updates; update++) {
    let batch = points;
    if (!usesAllPoints) {
      if (cursor >= n) {
        epoch++;
        order = shuffledIndexes(n, opts.seed + epoch);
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
  return { history, losses, diverged: endedWorse(losses) };
}
