import { describe, expect, test } from 'vitest';
import braking from '../../src/data/datasets/braking.json';
import { plainCoefficients, polyFit, polyPredict } from '../../src/ml/polynomial';
import { SQUARE_UNIT, view } from '../../src/playgrounds/featureSpaceState';

describe('the 3D picture: a curve in x is a flat plane over the two new inputs x and x² (shown as x² ÷ 100)', () => {
  const space = view();
  const model = polyFit(braking, 2)!;

  test('every data point sits at (x, x² ÷ 100, y), so that the three axes have numbers of a similar size', () => {
    expect(space.points).toHaveLength(24);
    space.points.forEach((p, i) => expect(p).toEqual({ x: braking[i].x, y: braking[i].x ** 2 / SQUARE_UNIT, z: braking[i].y }));
    expect(Math.max(...space.y)).toBeLessThan(2 * Math.max(...space.x));
  });

  test('the surface is flat: its height is a0 + a1·(first input) + a2·(second input)', () => {
    const [a0, a1, a2] = plainCoefficients(model);
    space.y.forEach((second, i) => space.x.forEach((first, j) => expect(space.z[i][j]).toBeCloseTo(a0 + a1 * first + a2 * SQUARE_UNIT * second, 9)));
    // flat means: equal steps along an axis change the height by equal amounts
    expect(space.z[0][2] - space.z[0][1]).toBeCloseTo(space.z[0][1] - space.z[0][0], 9);
  });

  test('a straight-line model is a plane that does not change along the second input', () => {
    const flat = view(1);
    flat.z.forEach((row) => expect(row).toEqual(flat.z[0]));
    expect(flat.z[0][1]).not.toBe(flat.z[0][0]);
  });

  test('the fitted curve lies on the plane, above the path (x, x²)', () => {
    space.curve.x.forEach((x, i) => {
      expect(space.curve.y[i]).toBeCloseTo((x * x) / SQUARE_UNIT, 9);
      expect(space.curve.z[i]).toBeCloseTo(polyPredict(model, x), 6);
    });
  });
});
