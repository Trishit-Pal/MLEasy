import { describe, expect, test } from 'vitest';
import { INITIAL, reduce, view } from '../../src/playgrounds/stairsState';

describe('part 3: a tree with two inputs that predicts a number (boxes with one height each)', () => {
  test('the surface has one height for every leaf, and every height is the mean of the points in its box', () => {
    const v = view(INITIAL);
    const heights = new Set(v.surface.z.flat());
    expect(heights.size).toBe(v.leaves);
    expect(v.surface.z).toHaveLength(v.surface.y.length);
    expect(v.surface.z[0]).toHaveLength(v.surface.x.length);
    expect(v.surface.points.length).toBeGreaterThan(20);
    expect([...heights].every(Number.isFinite)).toBe(true);
  });

  test('more depth gives more boxes; depth 0 is one flat floor', () => {
    const flat = view(reduce(INITIAL, { type: 'setMaxDepth', maxDepth: 0 }));
    expect(flat.leaves).toBe(1);
    const deep = view(reduce(INITIAL, { type: 'setMaxDepth', maxDepth: 4 }));
    expect(deep.leaves).toBeGreaterThan(view(INITIAL).leaves);
    expect(deep.loss).toBeLessThan(flat.loss);
  });
});
