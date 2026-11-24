import { describe, expect, test } from 'vitest';
import { clamp, clampOr, clipLineToBox, linspace, nearestPointIndex, paddedDomain, wholeOr } from '../../src/components/plot/geometry';

describe('axis range from data', () => {
  test('adds 10% of the range on each side', () => {
    expect(paddedDomain([0, 10])).toEqual([-1, 11]);
  });

  test('uses the smallest and largest value, in any order', () => {
    expect(paddedDomain([7, 0, 10, 3])).toEqual([-1, 11]);
  });

  test('gives a range of width 2 when all values are equal', () => {
    expect(paddedDomain([3, 3])).toEqual([2, 4]);
  });

  test('gives 0 to 1 when there are no values', () => {
    expect(paddedDomain([])).toEqual([0, 1]);
  });

  test('ignores values that are not finite', () => {
    expect(paddedDomain([0, NaN, 10, Infinity])).toEqual([-1, 11]);
  });

  test('takes a custom padding', () => {
    expect(paddedDomain([0, 10], 0.5)).toEqual([-5, 15]);
  });
});

describe('keeping a dragged point inside the graph', () => {
  test('a value past the top stops at the top', () => {
    expect(clamp(12, [0, 10])).toBe(10);
  });

  test('a value below the bottom stops at the bottom', () => {
    expect(clamp(-1, [0, 10])).toBe(0);
  });

  test('a value inside is unchanged', () => {
    expect(clamp(4, [0, 10])).toBe(4);
  });

  test('a value that is not a number becomes the bottom', () => {
    expect(clamp(NaN, [0, 10])).toBe(0);
  });

  test('infinity stops at the edge', () => {
    expect(clamp(Infinity, [0, 10])).toBe(10);
    expect(clamp(-Infinity, [0, 10])).toBe(0);
  });
});

describe('the part of a line that is inside the graph', () => {
  test('a rising line is cut where it leaves through the top', () => {
    expect(clipLineToBox({ w: 1, b: 0 }, [0, 10], [0, 5])).toEqual([{ x: 0, y: 0 }, { x: 5, y: 5 }]);
  });

  test('a falling line is cut at the bottom', () => {
    expect(clipLineToBox({ w: -1, b: 5 }, [0, 10], [0, 5])).toEqual([{ x: 0, y: 5 }, { x: 5, y: 0 }]);
  });

  test('a flat line runs the full width', () => {
    expect(clipLineToBox({ w: 0, b: 2 }, [0, 10], [0, 5])).toEqual([{ x: 0, y: 2 }, { x: 10, y: 2 }]);
  });

  test('a line above the whole graph is not drawn', () => {
    expect(clipLineToBox({ w: 0, b: 9 }, [0, 10], [0, 5])).toBeNull();
  });

  test('a steep line far to the side is not drawn', () => {
    expect(clipLineToBox({ w: 100, b: -5000 }, [0, 10], [0, 5])).toBeNull();
  });

  test('a line with numbers that are not finite is not drawn', () => {
    expect(clipLineToBox({ w: NaN, b: 0 }, [0, 10], [0, 5])).toBeNull();
    expect(clipLineToBox({ w: 1, b: Infinity }, [0, 10], [0, 5])).toBeNull();
  });
});

describe('which point a press grabs', () => {
  const points = [{ x: 100, y: 100 }, { x: 110, y: 100 }, { x: 300, y: 300 }];

  test('the nearest point wins when grab areas overlap', () => {
    expect(nearestPointIndex(points, { x: 108, y: 101 }, 16)).toBe(1);
    expect(nearestPointIndex(points, { x: 101, y: 99 }, 16)).toBe(0);
  });

  test('a press far from every point grabs nothing', () => {
    expect(nearestPointIndex(points, { x: 200, y: 200 }, 16)).toBeNull();
  });

  test('a press exactly at the reach limit still grabs', () => {
    expect(nearestPointIndex(points, { x: 316, y: 300 }, 16)).toBe(2);
  });

  test('no points means nothing to grab', () => {
    expect(nearestPointIndex([], { x: 1, y: 1 }, 16)).toBeNull();
  });
});

describe('evenly spaced values', () => {
  test('count values from low to high, both ends included', () => {
    expect(linspace(0, 10, 5)).toEqual([0, 2.5, 5, 7.5, 10]);
    expect(linspace(-3, 3, 2)).toEqual([-3, 3]);
  });

  test('every value is low + (high - low) * i / (count - 1), to the last bit, as in the copies it replaces', () => {
    const [low, high, count] = [0.3, 9.7, 61];
    linspace(low, high, count).forEach((value, i) => expect(value).toBe(low + ((high - low) * i) / (count - 1)));
  });

  test('count 0 gives no values and count 1 gives one value that is not a number, as the old copies did', () => {
    expect(linspace(0, 10, 0)).toEqual([]);
    expect(linspace(0, 10, 1)).toEqual([NaN]);
  });
});

describe('a setting kept inside its range', () => {
  test('a finite value is clamped into the range', () => {
    expect(clampOr(5, [0, 10], 3)).toBe(5);
    expect(clampOr(-2, [0, 10], 3)).toBe(0);
    expect(clampOr(12, [0, 10], 3)).toBe(10);
  });

  test('a value that is not a finite number gives the fallback, unchanged', () => {
    expect(clampOr(NaN, [0, 10], 3.5)).toBe(3.5);
    expect(clampOr(Infinity, [0, 10], 3.5)).toBe(3.5);
    expect(clampOr(-Infinity, [0, 10], 3.5)).toBe(3.5);
  });
});

describe('a whole-number setting kept inside its range', () => {
  test('a value in the range stays, one below or above is moved to the nearest end', () => {
    expect(wholeOr(4, [1, 8], 3)).toBe(4);
    expect(wholeOr(-2, [1, 8], 3)).toBe(1);
    expect(wholeOr(12, [1, 8], 3)).toBe(8);
  });

  test('a fraction is rounded to the nearest whole number', () => {
    expect(wholeOr(4.4, [1, 8], 3)).toBe(4);
    expect(wholeOr(4.5, [1, 8], 3)).toBe(5);
    expect(wholeOr(0.6, [0.5, 8], 3)).toBe(1);
  });

  test('a value that is not a finite number gives the fallback, unchanged', () => {
    expect(wholeOr(NaN, [1, 8], 3.5)).toBe(3.5);
    expect(wholeOr(Infinity, [1, 8], 3.5)).toBe(3.5);
    expect(wholeOr(-Infinity, [1, 8], 3.5)).toBe(3.5);
  });
});
