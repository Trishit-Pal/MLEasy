import { describe, expect, test } from 'vitest';
import cloud3d from '../../src/data/datasets/cloud3d.json';
import { pca } from '../../src/ml/pca';
import { INITIAL, KEPT_RANGE, reduce, view } from '../../src/playgrounds/cloudState';

describe('three numbers squeezed into fewer', () => {
  const ROWS = cloud3d.map((p) => [p.x, p.y, p.z]);
  const model = pca(ROWS);

  test('starts with 2 directions kept, which hold 99% of the spread', () => {
    const v = view(INITIAL);
    expect(INITIAL.kept).toBe(2);
    expect(v.shares).toHaveLength(3);
    v.shares.forEach((share, i) => expect(share).toBeCloseTo(model.ratios[i], 12));
    expect(v.keptShare).toBeCloseTo(model.ratios[0] + model.ratios[1], 12);
    expect(v.keptShare).toBeGreaterThan(0.99);
    expect(v.bars).toHaveLength(3);
    expect(v.bars.map((bar) => Boolean(bar.faint))).toEqual([false, false, true]);
  });

  test('the flat picture has one point for every row: its place along the first and the second direction', () => {
    const v = view(INITIAL);
    expect(v.flat).toHaveLength(80);
    const variance = (values: number[]) => values.reduce((sum, value) => sum + value * value, 0) / (values.length - 1);
    expect(variance(v.flat.map((p) => p.x))).toBeCloseTo(model.variances[0], 9);
    expect(variance(v.flat.map((p) => p.y))).toBeCloseTo(model.variances[1], 9);
  });

  test('the rebuilt points lie on the sheet, and the error is the spread that was dropped', () => {
    const two = view(INITIAL);
    expect(two.rebuilt).toHaveLength(80);
    // on the sheet: seen from the mean, a rebuilt point has no part along the third direction
    const [nx, ny, nz] = model.components[2];
    for (const p of two.rebuilt) expect(nx * (p.x - model.mean[0]) + ny * (p.y - model.mean[1]) + nz * (p.z - model.mean[2])).toBeCloseTo(0, 9);
    // while the original points do stick out of it a little
    expect(Math.max(...two.original.map((p) => Math.abs(nx * (p.x - model.mean[0]) + ny * (p.y - model.mean[1]) + nz * (p.z - model.mean[2]))))).toBeGreaterThan(0.2);
    expect(two.error).toBeCloseTo((model.variances[2] * 79) / 80, 9);
    const one = view(reduce(INITIAL, { type: 'setKept', kept: 1 }));
    expect(one.error).toBeCloseTo(((model.variances[1] + model.variances[2]) * 79) / 80, 9);
    expect(view(reduce(INITIAL, { type: 'setKept', kept: 3 })).error).toBeCloseTo(0, 12);
    expect(one.bars.map((bar) => Boolean(bar.faint))).toEqual([false, true, true]);
  });

  test('the sheet is the flat surface through the mean that holds the first two directions', () => {
    const { sheet } = view(INITIAL);
    const [nx, ny, nz] = model.components[2];
    const row = 3;
    const column = 7;
    const offset = nx * (sheet.x[column] - model.mean[0]) + ny * (sheet.y[row] - model.mean[1]) + nz * (sheet.z[row][column] - model.mean[2]);
    expect(offset).toBeCloseTo(0, 9);
    expect(sheet.z.flat().every(Number.isFinite)).toBe(true);
  });

  test('the number of kept directions stays between 1 and 3; Reset brings back 2', () => {
    expect(reduce(INITIAL, { type: 'setKept', kept: 0 }).kept).toBe(KEPT_RANGE[0]);
    expect(reduce(INITIAL, { type: 'setKept', kept: 9 }).kept).toBe(KEPT_RANGE[1]);
    expect(reduce(INITIAL, { type: 'setKept', kept: NaN })).toEqual(INITIAL);
    expect(reduce(reduce(INITIAL, { type: 'setKept', kept: 1 }), { type: 'reset' })).toEqual(INITIAL);
  });
});
