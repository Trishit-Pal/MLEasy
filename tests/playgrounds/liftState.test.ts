import { describe, expect, test } from 'vitest';
import { CLASS_DATASETS } from '../../src/ml/classData';
import { INITIAL, LIFT_RANGE, reduce, view } from '../../src/playgrounds/liftState';

describe('the lifting picture: a ring becomes separable when a third number is added', () => {
  test('every point is lifted to its squared distance from the centre; the inner group ends up low and the ring high', () => {
    const v = view(INITIAL);
    expect(v.points).toHaveLength(CLASS_DATASETS.circles.points.length);
    v.points.forEach((p) => expect(p.z).toBeCloseTo((p.x - v.centre.x) ** 2 + (p.y - v.centre.y) ** 2, 12));
    expect(v.innerTop).toBeLessThan(v.outerBottom);
  });

  test('a flat plane between the two groups sorts every point right; a plane below or above all of them does not', () => {
    const between = view(reduce(INITIAL, { type: 'setHeight', height: (view(INITIAL).innerTop + view(INITIAL).outerBottom) / 2 }));
    expect(between.accuracy).toBe(1);
    expect(view(reduce(INITIAL, { type: 'setHeight', height: LIFT_RANGE[0] })).accuracy).toBeLessThan(0.6);
    expect(view(reduce(INITIAL, { type: 'setHeight', height: LIFT_RANGE[1] })).accuracy).toBeLessThan(0.6);
  });

  test('the plane is flat at the chosen height, the first view is not yet perfect, and the height stays in range', () => {
    const v = view(INITIAL);
    expect(new Set(v.plane.z.flat())).toEqual(new Set([INITIAL.height]));
    expect(v.accuracy).toBeLessThan(1);
    expect(reduce(INITIAL, { type: 'setHeight', height: 999 }).height).toBe(LIFT_RANGE[1]);
    expect(reduce(INITIAL, { type: 'setHeight', height: NaN })).toEqual(INITIAL);
    expect(reduce(reduce(INITIAL, { type: 'setHeight', height: 9 }), { type: 'reset' })).toEqual(INITIAL);
  });

  test('the circle on the floor where the plane cuts the bowl has the radius of the square root of the height', () => {
    const v = view(reduce(INITIAL, { type: 'setHeight', height: 4 }));
    expect(v.radius).toBeCloseTo(2, 12);
  });
});
