import { describe, expect, test } from 'vitest';
import { SURFACES, heightGrid } from '../../src/ml/surfaces';

describe('height grid for the colour map', () => {
  test('row 0 is the bottom of the graph and column 0 the left', () => {
    const grid = heightGrid(SURFACES.valley, 5, 3);
    expect(grid).toHaveLength(3);
    expect(grid[0]).toHaveLength(5);
    expect(grid[0][0]).toBe(SURFACES.valley.f({ x: -5, y: -2.5 }));
    expect(grid[2][4]).toBe(SURFACES.valley.f({ x: 5, y: 2.5 }));
    expect(grid[1][2]).toBe(0); // the middle of the valley
  });
});
