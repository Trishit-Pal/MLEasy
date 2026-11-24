import { describe, expect, test } from 'vitest';
import { mean } from '../../src/ml/stats';

describe('the shared mean', () => {
  test('adds the values from left to right and divides by how many there are', () => {
    expect(mean([2, 4, 9])).toBe(5);
    expect(mean([0.1, 0.2, 0.3])).toBe((0.1 + 0.2 + 0.3) / 3); // the same order of additions, so the same last digit
    expect(mean([-3])).toBe(-3);
  });

  test('an empty list gives NaN, exactly as the copies it replaced did (every caller checks for that itself)', () => {
    expect(mean([])).toBeNaN();
  });
});
