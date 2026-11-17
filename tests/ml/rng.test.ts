import { describe, expect, test } from 'vitest';
import { gaussian, mulberry32 } from '../../src/ml/rng';

function take(rand: () => number, count: number): number[] {
  return Array.from({ length: count }, () => rand());
}

describe('seeded random numbers', () => {
  test('the same seed gives the same numbers', () => {
    expect(take(mulberry32(42), 5)).toEqual(take(mulberry32(42), 5));
  });

  test('different seeds give different numbers', () => {
    expect(take(mulberry32(1), 5)).not.toEqual(take(mulberry32(2), 5));
  });

  test('numbers are at least 0 and below 1', () => {
    for (const value of take(mulberry32(7), 1000)) {
      expect(value).toBeGreaterThanOrEqual(0);
      expect(value).toBeLessThan(1);
    }
  });

  test('gaussian draws have mean near 0 and spread near 1', () => {
    const rand = mulberry32(123);
    const draws = Array.from({ length: 10_000 }, () => gaussian(rand));
    const mean = draws.reduce((sum, v) => sum + v, 0) / draws.length;
    const sd = Math.sqrt(draws.reduce((sum, v) => sum + (v - mean) ** 2, 0) / draws.length);
    expect(Math.abs(mean)).toBeLessThan(0.05);
    expect(Math.abs(sd - 1)).toBeLessThan(0.05);
    expect(draws.every(Number.isFinite)).toBe(true);
  });
});
