// Populations, seeded sampling, sample means and standard error for the Central Limit Theorem lesson.

import { gaussian, mulberry32 } from './rng';

export type Population = 'skewed' | 'two-bumps' | 'die' | 'rare-yes';

const BUMP_SD = 0.8;

/** Exact analytical mean and population spread (sigma, dividing by n) for each population. */
export function populationFacts(p: Population): { mean: number; spread: number } {
  switch (p) {
    case 'skewed':
      // Exponential(rate = 1)
      return { mean: 1, spread: 1 };
    case 'two-bumps':
      // Equal 50/50 mixture of N(2, 0.8^2) and N(8, 0.8^2): variance = 0.8^2 + 3^2 = 9.64
      return { mean: 5, spread: Math.sqrt(BUMP_SD * BUMP_SD + 9) };
    case 'die':
      // Fair six-sided die {1, 2, 3, 4, 5, 6}: variance = 35 / 12
      return { mean: 3.5, spread: Math.sqrt(35 / 12) };
    case 'rare-yes':
      // Bernoulli(p = 0.1): variance = 0.1 * 0.9 = 0.09
      return { mean: 0.1, spread: 0.3 };
  }
}

/** One draw from population p using the provided uniform [0, 1) source. */
export function drawFrom(p: Population, rand: () => number): number {
  switch (p) {
    case 'skewed':
      return -Math.log(1 - rand());
    case 'two-bumps':
      return (rand() < 0.5 ? 2 : 8) + BUMP_SD * gaussian(rand);
    case 'die':
      return 1 + Math.floor(rand() * 6);
    case 'rare-yes':
      return rand() < 0.1 ? 1 : 0;
  }
}

/** Draws howMany independent samples of size sampleSize and returns each sample's mean. */
export function sampleMeans(p: Population, sampleSize: number, howMany: number, seed: number): number[] {
  if (!Number.isInteger(sampleSize) || sampleSize < 1) {
    throw new RangeError('sampleSize must be a whole number of at least 1');
  }
  if (!Number.isInteger(howMany) || howMany < 0) {
    throw new RangeError('howMany must be a whole number from 0');
  }
  const rand = mulberry32(seed);
  const means = new Array<number>(howMany);
  for (let i = 0; i < howMany; i++) {
    let total = 0;
    for (let j = 0; j < sampleSize; j++) total += drawFrom(p, rand);
    means[i] = total / sampleSize;
  }
  return means;
}

/** Theoretical spread of the sample mean: population spread divided by sqrt(sampleSize). */
export function standardError(spread: number, sampleSize: number): number {
  if (!Number.isFinite(spread) || spread < 0) throw new RangeError('spread must be finite and at least 0');
  if (!Number.isFinite(sampleSize) || sampleSize < 1) throw new RangeError('sampleSize must be at least 1');
  return spread / Math.sqrt(sampleSize);
}
