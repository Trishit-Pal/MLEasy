import { describe, expect, test } from 'vitest';
import { INITIAL, WAVY, reduce, view } from '../../src/playgrounds/numberTreeState';

describe('part 2: a tree that predicts a number (a staircase)', () => {
  test('starts with 2 questions in a row on the wavy data: 4 steps', () => {
    const v = view(INITIAL);
    expect(WAVY).toHaveLength(40);
    expect(v.leaves).toBe(4);
    expect(v.loss).toBeGreaterThan(0);
  });

  test('the model is a step function: flat pieces, each at the mean of its points, with a jump at every question', () => {
    const v = view(INITIAL);
    const heights = new Set(v.steps.map((p) => p.y));
    expect(heights.size).toBe(4);
    expect(v.steps[0].x).toBe(v.xDomain[0]);
    expect(v.steps[v.steps.length - 1].x).toBe(v.xDomain[1]);
    for (let i = 1; i < v.steps.length; i++) expect(v.steps[i].x).toBeGreaterThanOrEqual(v.steps[i - 1].x);
  });

  test('more depth gives more steps and a smaller loss on the training points; depth 0 is one flat line at the mean', () => {
    const losses = [0, 1, 2, 3, 4, 5, 6].map((maxDepth) => view(reduce(INITIAL, { type: 'setMaxDepth', maxDepth })).loss);
    for (let i = 1; i < losses.length; i++) expect(losses[i]).toBeLessThanOrEqual(losses[i - 1] + 1e-12);
    const flat = view(reduce(INITIAL, { type: 'setMaxDepth', maxDepth: 0 }));
    expect(flat.leaves).toBe(1);
    const mean = WAVY.reduce((sum, p) => sum + p.y, 0) / WAVY.length;
    expect(flat.steps.every((p) => Math.abs(p.y - mean) < 1e-9)).toBe(true);
    expect(reduce(INITIAL, { type: 'setMaxDepth', maxDepth: 99 }).maxDepth).toBe(6);
  });
});
