// t-SNE: a flat picture of data with many inputs, in which points that are neighbours in the data stay neighbours.
// This is the exact method (every pair of points is looked at), which is fine for a few hundred points.
// It has random numbers inside, so it is tested on behaviour (tests/ml/tsne.test.ts), not against fixed numbers.

import type { Point } from './linearRegression';
import { gaussian, mulberry32 } from './rng';

export const TSNE_ITERATIONS = 500;
const FRAME_EVERY = 10;
/** For the first iterations the pull between neighbours is made stronger, so that groups form early. */
const EXAGGERATION = 4;
export const EXAGGERATION_ITERATIONS = 100;
const LEARNING_RATE = 100;
const TINY = 1e-12;

export type TsneFrame = { iteration: number; layout: Point[]; /** how badly the picture fits the neighbours of the data (lower is better) */ cost: number };

/** The perplexity must be clearly smaller than the number of points: it is brought into 2 … (n − 1) ÷ 3. */
export function effectivePerplexity(n: number, perplexity: number): number {
  const highest = Math.max(1, (n - 1) / 3);
  if (!Number.isFinite(perplexity)) return Math.min(2, highest);
  return Math.min(highest, Math.max(Math.min(2, highest), perplexity));
}

function squaredDistances(rows: number[][]): number[][] {
  // squares are written as plain multiplications: the power operator can differ in its last digit between slow and optimised
  // code, and t-SNE magnifies that until the same seed gives another picture
  return rows.map((a) => rows.map((b) => a.reduce((sum, value, k) => sum + (value - b[k]) * (value - b[k]), 0)));
}

/**
 * For every point i, a share for every other point j: how much j counts as a neighbour of i.
 * The shares fall with the distance like a bell. The width of the bell is chosen for each point so that
 * the point has about `perplexity` real neighbours.
 */
export function conditionalAffinities(rows: number[][], perplexity: number): number[][] {
  const n = rows.length;
  const distances = squaredDistances(rows);
  const target = Math.log(effectivePerplexity(n, perplexity));
  return distances.map((row, i) => {
    let beta = 1; // 1 ÷ (2 × width²)
    let low = 0;
    let high = Infinity;
    let shares = row.map(() => 0);
    for (let attempt = 0; attempt < 60; attempt++) {
      let total = 0;
      for (let j = 0; j < n; j++) {
        shares[j] = j === i ? 0 : Math.exp(-row[j] * beta);
        total += shares[j];
      }
      if (n < 2) break; // no other point: nothing to share
      if (!(total > 0)) {
        // every other point is too far for this width (the bell is exactly 0 there): make the bell wider
        high = beta;
        beta = (beta + low) / 2;
        continue;
      }
      let entropy = 0;
      for (let j = 0; j < n; j++) {
        shares[j] /= total;
        if (shares[j] > TINY) entropy -= shares[j] * Math.log(shares[j]);
      }
      if (Math.abs(entropy - target) < 1e-6) break;
      if (entropy > target) {
        low = beta; // too many neighbours: make the bell narrower
        beta = high === Infinity ? beta * 2 : (beta + high) / 2;
      } else {
        high = beta;
        beta = (beta + low) / 2;
      }
    }
    return shares;
  });
}

/** The table that t-SNE tries to keep: the shares made equal in both directions, adding up to 1 in total. */
export function pairwiseAffinities(rows: number[][], perplexity: number): number[][] {
  const conditional = conditionalAffinities(rows, perplexity);
  const n = rows.length;
  return conditional.map((row, i) => row.map((value, j) => (n > 0 ? (value + conditional[j][i]) / (2 * n) : 0)));
}

// The two loops below run over every pair of points in every iteration. They are plain functions of the module,
// not functions made anew inside every run: in tests under load, the same loops written inside runTsne sometimes
// gave a part of the sum for the very first frame of a run (seen with Node 24; the picture itself was never wrong).

/** Fills `closeness` with 1 ÷ (1 + squared distance in the picture) for every pair of points. Returns the sum over all pairs. */
function measureCloseness(y: number[][], closeness: Float64Array[]): number {
  const n = y.length;
  let total = 0;
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const dx = y[i][0] - y[j][0];
      const dy = y[i][1] - y[j][1];
      const value = 1 / (1 + dx * dx + dy * dy);
      closeness[i][j] = value;
      closeness[j][i] = value;
      total += 2 * value;
    }
  }
  return total;
}

/** How badly the picture fits the neighbours of the data: the shares of the data compared with the shares of the picture. */
function costOf(p: number[][], closeness: Float64Array[], total: number): number {
  const n = p.length;
  let cost = 0;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      if (i !== j && p[i][j] > TINY) cost += p[i][j] * Math.log(p[i][j] / Math.max(closeness[i][j] / total, TINY));
    }
  }
  return cost;
}

/** Moves the points of the picture step by step, so that neighbours in the data become neighbours in the picture. */
export function runTsne(rows: number[][], options: { perplexity: number; seed: number }): TsneFrame[] {
  const n = rows.length;
  if (n === 0) return [];
  const rand = mulberry32(options.seed);
  const y = rows.map(() => [gaussian(rand) * 1e-4, gaussian(rand) * 1e-4]);
  if (n < 3) return [{ iteration: 0, layout: rows.map(() => ({ x: 0, y: 0 })), cost: 0 }];

  const p = pairwiseAffinities(rows, options.perplexity);
  const speed = y.map(() => [0, 0]);
  const gains = y.map(() => [1, 1]);
  const closeness = Array.from({ length: n }, () => new Float64Array(n)); // 1 ÷ (1 + squared distance in the picture)

  const measure = () => measureCloseness(y, closeness);
  const frame = (iteration: number, total: number): TsneFrame => ({ iteration, layout: y.map(([px, py]) => ({ x: px, y: py })), cost: costOf(p, closeness, total) });

  const frames = [frame(0, measure())];
  for (let iteration = 1; iteration <= TSNE_ITERATIONS; iteration++) {
    const total = measure();
    const pull = iteration <= EXAGGERATION_ITERATIONS ? EXAGGERATION : 1;
    const momentum = iteration <= EXAGGERATION_ITERATIONS ? 0.5 : 0.8;
    for (let i = 0; i < n; i++) {
      // neighbours in the data pull the point towards them; every point of the picture pushes it away a little
      let gx = 0;
      let gy = 0;
      for (let j = 0; j < n; j++) {
        if (j === i) continue;
        const force = 4 * (pull * p[i][j] - closeness[i][j] / total) * closeness[i][j];
        gx += force * (y[i][0] - y[j][0]);
        gy += force * (y[i][1] - y[j][1]);
      }
      [gx, gy].forEach((gradient, d) => {
        // a step size for every coordinate that grows while the direction stays the same and shrinks when it flips
        gains[i][d] = Math.max(0.01, Math.sign(gradient) === Math.sign(speed[i][d]) ? gains[i][d] * 0.8 : gains[i][d] + 0.2);
        speed[i][d] = momentum * speed[i][d] - LEARNING_RATE * gains[i][d] * gradient;
      });
    }
    let meanX = 0;
    let meanY = 0;
    for (let i = 0; i < n; i++) {
      y[i][0] += speed[i][0];
      y[i][1] += speed[i][1];
      meanX += y[i][0] / n;
      meanY += y[i][1] / n;
    }
    for (let i = 0; i < n; i++) {
      y[i][0] -= meanX;
      y[i][1] -= meanY;
    }
    if (iteration % FRAME_EVERY === 0) frames.push(frame(iteration, measure()));
  }
  return frames;
}

/**
 * How well a picture keeps the neighbours, between 0 and 1 (as scikit-learn's `trustworthiness`):
 * it is lowered for every point that is among the k closest in the picture but was not among the k closest in the data,
 * the more so the farther away that point really was.
 */
export function trustworthiness(rows: number[][], layout: Point[], k: number): number {
  const n = rows.length;
  if (n < 2 * k + 2 || k < 1) return 1;
  const data = squaredDistances(rows);
  let penalty = 0;
  for (let i = 0; i < n; i++) {
    const others = rows.map((_, j) => j).filter((j) => j !== i);
    const byData = others.slice().sort((a, b) => data[i][a] - data[i][b] || a - b);
    const rank = new Map(byData.map((j, position) => [j, position + 1])); // 1 = the closest in the data
    const flat = (j: number) => (layout[i].x - layout[j].x) * (layout[i].x - layout[j].x) + (layout[i].y - layout[j].y) * (layout[i].y - layout[j].y);
    const byPicture = others.slice().sort((a, b) => flat(a) - flat(b) || a - b).slice(0, k);
    for (const j of byPicture) penalty += Math.max(0, rank.get(j)! - k);
  }
  return 1 - (2 / (n * k * (2 * n - 3 * k - 1))) * penalty;
}
