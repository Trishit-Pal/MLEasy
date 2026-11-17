// Seeded random numbers. The same seed always gives the same numbers,
// so a class sees the same graph every time. Math.random() is never used for data.

/** Returns a function that gives a new number in [0, 1) on every call. */
export function mulberry32(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** One draw from the bell curve with mean 0 and spread 1 (Box-Muller). */
export function gaussian(rand: () => number): number {
  const u = 1 - rand(); // (0, 1], so log(u) is never -Infinity
  const v = rand();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}
