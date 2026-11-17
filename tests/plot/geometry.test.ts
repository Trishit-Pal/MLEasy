import { describe, expect, test } from 'vitest';
import { clamp, clipLineToBox, nearestPointIndex, paddedDomain } from '../../src/components/plot/geometry';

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
