import { describe, expect, test } from 'vitest';
import fixture from '../fixtures/statistics.json';
import { mulberry32 } from '../../src/ml/rng';
import { drawFrom, populationFacts, sampleMeans, standardError, type Population } from '../../src/ml/sampling';

const POPULATIONS: Population[] = ['skewed', 'two-bumps', 'die', 'rare-yes'];
const samplingFixture = fixture.sampling as Record<Population, { mean: number; spread: number }>;

function sampleSpread(values: number[]): number {
  const mean = values.reduce((a, b) => a + b, 0) / values.length;
  return Math.sqrt(values.reduce((acc, v) => acc + (v - mean) ** 2, 0) / values.length);
}

describe('sampling and Central Limit Theorem math', () => {
  test.each(POPULATIONS)('%s: populationFacts agrees with 1,000,000 NumPy draws within 1%', (pop) => {
    const facts = populationFacts(pop);
    const ref = samplingFixture[pop];
    expect(Math.abs(facts.mean - ref.mean) / Math.max(1, Math.abs(ref.mean))).toBeLessThan(0.01);
    expect(Math.abs(facts.spread - ref.spread) / Math.max(1, Math.abs(ref.spread))).toBeLessThan(0.01);
  });

  test.each(POPULATIONS)('%s: spread of 5,000 averages stays within 5% of standardError for n = 1, 5, 30, 100', (pop) => {
    const { spread } = populationFacts(pop);
    for (const n of [1, 5, 30, 100]) {
      const means = sampleMeans(pop, n, 5000, 101 + n);
      expect(means).toHaveLength(5000);
      const gotSpread = sampleSpread(means);
      const expectedSe = standardError(spread, n);
      expect(Math.abs(gotSpread - expectedSe) / expectedSe, `${pop} n=${n}`).toBeLessThan(0.05);
    }
  });

  test('same seed produces identical averages, and different seeds differ', () => {
    const a = sampleMeans('skewed', 10, 20, 42);
    const b = sampleMeans('skewed', 10, 20, 42);
    const c = sampleMeans('skewed', 10, 20, 43);
    expect(a).toEqual(b);
    expect(a).not.toEqual(c);
  });

  test('standardError halves when sample size quadruples and refuses non-positive sizes', () => {
    expect(standardError(6, 4)).toBeCloseTo(3, 12);
    expect(standardError(6, 16)).toBeCloseTo(1.5, 12);
    expect(() => standardError(6, 0)).toThrow(RangeError);
    expect(() => sampleMeans('die', 0, 10, 1)).toThrow(RangeError);
  });

  test('drawFrom yields valid values inside each population support', () => {
    const rand = mulberry32(7);
    for (let i = 0; i < 100; i++) {
      expect(drawFrom('skewed', rand)).toBeGreaterThanOrEqual(0);
      expect([1, 2, 3, 4, 5, 6]).toContain(drawFrom('die', rand));
      expect([0, 1]).toContain(drawFrom('rare-yes', rand));
      expect(Number.isFinite(drawFrom('two-bumps', rand))).toBe(true);
    }
  });
});
