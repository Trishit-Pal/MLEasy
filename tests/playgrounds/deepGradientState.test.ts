import { describe, expect, test } from 'vitest';
import { DEEP_LAYERS, view } from '../../src/playgrounds/deepGradientState';

describe('the size of the gradient in every layer of a deep network', () => {
  test('nine layers of weights; with the sigmoid the gradient shrinks by many powers of ten on the way back', () => {
    const v = view('sigmoid', 1);
    expect(DEEP_LAYERS).toBe(9);
    expect(v.sizes).toHaveLength(9);
    expect(v.sizes[8] / v.sizes[0]).toBeGreaterThan(10000);
    expect(v.curve.map((p) => p.x)).toEqual([1, 2, 3, 4, 5, 6, 7, 8, 9]);
    expect(v.curve[0].y).toBeCloseTo(Math.log10(v.sizes[0]), 9);
    expect(v.verdict).toContain('fades');
  });

  test('with ReLU the starting size decides: tiny gradients for small weights, a healthy size near 1.4, huge ones for big weights', () => {
    const [small, good, big] = [view('relu', 0.5), view('relu', 1.4), view('relu', 3)];
    expect(Math.max(...small.sizes)).toBeLessThan(1e-4);
    expect(Math.max(...big.sizes)).toBeGreaterThan(1);
    expect(good.sizes.every((size) => size > 1e-4 && size < 1)).toBe(true);
    expect(small.verdict).toContain('almost 0');
    expect(big.verdict).toContain('huge');
    expect(good.verdict).toContain('healthy');
  });

  test('a starting size of 0, or one that is not a number: no error, nothing that is not finite', () => {
    for (const scale of [0, NaN, 99]) {
      const v = view('tanh', scale);
      expect(v.curve.every((p) => Number.isFinite(p.y))).toBe(true);
      expect(v.sizes.every(Number.isFinite)).toBe(true);
    }
    expect(view('relu', 0).verdict).toContain('almost 0');
  });
});
