import { describe, expect, test } from 'vitest';
import { INITIAL, computeModel, reduce, view } from '../../src/playgrounds/boostedSurfaceState';

describe('the 3D picture: the sum of small trees over two inputs', () => {
  const model = computeModel(INITIAL);

  test('with 0 trees the surface is flat at the mean; the loss falls as trees are added', () => {
    const none = view(reduce(INITIAL, { type: 'setRounds', rounds: 0 }), model);
    const heights = none.surface.z.flat();
    expect(Math.max(...heights) - Math.min(...heights)).toBeLessThan(1e-9);
    const few = view(reduce(INITIAL, { type: 'setRounds', rounds: 5 }), model);
    const many = view(reduce(INITIAL, { type: 'setRounds', rounds: 50 }), model);
    expect(few.loss).toBeLessThan(none.loss);
    expect(many.loss).toBeLessThan(few.loss);
    expect(many.surface.z.flat().every(Number.isFinite)).toBe(true);
    expect(new Set(many.surface.z.flat().map((v) => v.toFixed(6))).size).toBeGreaterThan(new Set(few.surface.z.flat().map((v) => v.toFixed(6))).size);
  });

  test('the rounds stay between 0 and 50 and Reset brings back the start', () => {
    expect(reduce(INITIAL, { type: 'setRounds', rounds: -4 }).rounds).toBe(0);
    expect(reduce(INITIAL, { type: 'setRounds', rounds: 400 }).rounds).toBe(50);
    expect(reduce(INITIAL, { type: 'setRounds', rounds: NaN })).toEqual(INITIAL);
    expect(reduce(reduce(INITIAL, { type: 'setRounds', rounds: 3 }), { type: 'reset' })).toEqual(INITIAL);
  });
});
