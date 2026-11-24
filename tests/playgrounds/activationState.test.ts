import { describe, expect, test } from 'vitest';
import { ACTIVATION_DOMAIN, view } from '../../src/playgrounds/activationState';

describe('the graph of the activation functions', () => {
  test('four curves and their slopes, and the values at the chosen input', () => {
    const v = view(2);
    expect(v.curves.map((curve) => curve.id)).toEqual(['step', 'sigmoid', 'tanh', 'relu']);
    expect(v.slopes.map((curve) => curve.id)).toEqual(['step', 'sigmoid', 'tanh', 'relu']);
    const row = (id: string) => v.rows.find((r) => r.id === id)!;
    expect(row('sigmoid').value).toBeCloseTo(0.8808, 4);
    expect(row('sigmoid').slope).toBeCloseTo(0.105, 3);
    expect(row('tanh').value).toBeCloseTo(0.964, 3);
    expect(row('relu')).toMatchObject({ value: 2, slope: 1 });
    expect(row('step')).toMatchObject({ value: 1, slope: 0 });
    expect(v.marks).toHaveLength(4);
  });

  test('the input is kept inside the graph, and nothing is ever not a number', () => {
    expect(view(99).z).toBe(ACTIVATION_DOMAIN[1]);
    expect(view(NaN).z).toBe(0);
    for (const z of [-6, 0, 6]) {
      const v = view(z);
      expect([...v.curves, ...v.slopes].every((curve) => curve.points.every((p) => Number.isFinite(p.x) && Number.isFinite(p.y)))).toBe(true);
    }
  });

  test('far from 0 the slopes of sigmoid and tanh are almost 0: such a neuron learns very slowly', () => {
    const v = view(6);
    expect(v.rows.find((r) => r.id === 'sigmoid')!.slope).toBeLessThan(0.003);
    expect(v.rows.find((r) => r.id === 'tanh')!.slope).toBeLessThan(0.0001);
    expect(v.rows.find((r) => r.id === 'relu')!.slope).toBe(1);
  });
});
