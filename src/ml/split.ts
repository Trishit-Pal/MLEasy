// Splitting data into a part to learn from and a part to check on.

import { mulberry32 } from './rng';

/** A random order of 0..n-1 that depends only on the seed (Fisher-Yates shuffle). */
export function shuffledIndexes(n: number, seed: number): number[] {
  const rand = mulberry32(seed);
  const order = Array.from({ length: n }, (_, i) => i);
  for (let i = n - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [order[i], order[j]] = [order[j], order[i]];
  }
  return order;
}

export type Split<T> = { train: T[]; test: T[]; trainIndex: number[]; testIndex: number[] };

/**
 * Shuffles the items, then keeps `testShare` of them (0..1) for testing.
 * With 2 or more items neither part is ever empty. With fewer than 2, everything goes to training.
 */
export function trainTestSplit<T>(items: T[], testShare: number, seed: number): Split<T> {
  const n = items.length;
  const order = shuffledIndexes(n, seed);
  if (n < 2) return { train: items.slice(), test: [], trainIndex: order, testIndex: [] };

  const share = Number.isFinite(testShare) ? testShare : 0;
  const testCount = Math.min(n - 1, Math.max(1, Math.round(n * share)));
  const testIndex = order.slice(0, testCount);
  const trainIndex = order.slice(testCount);
  return { train: trainIndex.map((i) => items[i]), test: testIndex.map((i) => items[i]), trainIndex, testIndex };
}

/**
 * Splits the indexes 0..n-1 into k shuffled groups ("folds") of almost equal size.
 * k is kept between 2 and n so that no fold is empty. Fewer than 2 items give no folds.
 */
export function kFolds(n: number, k: number, seed: number): number[][] {
  if (n < 2) return [];
  const count = Math.min(n, Math.max(2, Math.round(Number.isFinite(k) ? k : 2)));
  const folds: number[][] = Array.from({ length: count }, () => []);
  shuffledIndexes(n, seed).forEach((index, position) => folds[position % count].push(index));
  return folds;
}
