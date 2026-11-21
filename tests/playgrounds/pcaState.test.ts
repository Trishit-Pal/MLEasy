import { describe, expect, test } from 'vitest';
import cloud3d from '../../src/data/datasets/cloud3d.json';
import { CLUSTER_DATASETS } from '../../src/ml/clusterData';
import { pca } from '../../src/ml/pca';
import { ANGLE_RANGE, CLOUD_INITIAL, INITIAL, KEPT_RANGE, cloudView, reduce, reduceCloud, view, type Action, type State } from '../../src/playgrounds/pcaState';

function after(...actions: Action[]): State {
  return actions.reduce(reduce, INITIAL);
}
const STRETCHED = CLUSTER_DATASETS.stretched.points;
const MODEL = pca(STRETCHED.map((p) => [p.x, p.y]));

describe('the PCA playground with the line that can be turned', () => {
  test('starts on the three long tilted groups with the line at 0 degrees (level)', () => {
    const v = view(INITIAL);
    expect(INITIAL.angle).toBe(0);
    expect(INITIAL.data.dataset).toBe('stretched');
    expect(v.dataCount).toBe(90);
    expect(v.points).toHaveLength(91); // the data points and the mean
    expect(v.points[90]).toMatchObject({ x: MODEL.mean[0], y: MODEL.mean[1], shape: 'diamond' });
    expect(v.message).toBeNull();
  });

  test('the spread kept and the spread lost always add up to the total spread', () => {
    for (const angle of [0, 17, 39, 90, 133, 180]) {
      const v = view(after({ type: 'setAngle', angle }));
      expect(v.kept + v.lost).toBeCloseTo(v.total, 9);
      expect(v.total).toBeCloseTo(MODEL.variances[0] + MODEL.variances[1], 9);
      expect(v.keptShare).toBeCloseTo(v.kept / v.total, 12);
    }
  });

  test('a level line keeps the spread of the first input; an upright line keeps the spread of the second', () => {
    const spread = (values: number[]) => {
      const mean = values.reduce((sum, v) => sum + v, 0) / values.length;
      return values.reduce((sum, v) => sum + (v - mean) ** 2, 0) / (values.length - 1);
    };
    expect(view(INITIAL).kept).toBeCloseTo(spread(STRETCHED.map((p) => p.x)), 9);
    expect(view(after({ type: 'setAngle', angle: 90 })).kept).toBeCloseTo(spread(STRETCHED.map((p) => p.y)), 9);
  });

  test('the best angle is the first direction of PCA, and no other angle keeps more', () => {
    const v = view(INITIAL);
    expect(v.bestAngle).toBeCloseTo((Math.atan2(MODEL.components[0][1], MODEL.components[0][0]) * 180) / Math.PI, 9);
    expect(v.bestShare).toBeCloseTo(MODEL.ratios[0], 12);
    const best = view(after({ type: 'snapToBest' }));
    expect(best.keptShare).toBeGreaterThan(MODEL.ratios[0] - 0.001); // the slider moves in whole degrees
    for (let angle = 0; angle <= 180; angle += 5) expect(view(after({ type: 'setAngle', angle })).kept).toBeLessThanOrEqual(MODEL.variances[0] + 1e-9);
  });

  test('every point is joined to its closest place on the line, and these short lines meet the line at a right angle', () => {
    const state = after({ type: 'setAngle', angle: 30 });
    const v = view(state);
    expect(v.droplines).toHaveLength(90);
    const along = { x: Math.cos(Math.PI / 6), y: Math.sin(Math.PI / 6) };
    v.droplines.forEach((path, i) => {
      const [from, to] = path.points;
      expect(from).toEqual(STRETCHED[i]);
      expect((to.x - from.x) * along.x + (to.y - from.y) * along.y).toBeCloseTo(0, 9);
    });
    expect(v.droplines.filter((path) => path.label !== '')).toHaveLength(1);
    // the mean of the squared lengths of these short lines is the spread that is lost (with n - 1 below the line)
    const squares = v.droplines.map((path) => (path.points[1].x - path.points[0].x) ** 2 + (path.points[1].y - path.points[0].y) ** 2);
    expect(squares.reduce((sum, s) => sum + s, 0) / 89).toBeCloseTo(v.lost, 9);
  });

  test('the line runs through the mean, and the two arrows show the directions of PCA with a length of one spread each', () => {
    const v = view(after({ type: 'setAngle', angle: 45 }));
    const [a, b] = v.line;
    expect((MODEL.mean[1] - a.y) * (b.x - a.x)).toBeCloseTo((MODEL.mean[0] - a.x) * (b.y - a.y), 6);
    expect(v.arrows).toHaveLength(2);
    v.arrows.forEach((arrow, i) => {
      expect(arrow.from).toEqual({ x: MODEL.mean[0], y: MODEL.mean[1] });
      expect(Math.hypot(arrow.to.x - arrow.from.x, arrow.to.y - arrow.from.y)).toBeCloseTo(Math.sqrt(MODEL.variances[i]), 9);
    });
  });

  test('the curve shows the share kept for every angle; its top is at the best angle', () => {
    const v = view(after({ type: 'setAngle', angle: 60 }));
    expect(v.curve[0].x).toBe(0);
    expect(v.curve.at(-1)!.x).toBe(180);
    expect(v.curve[v.curveHead].x).toBe(60);
    const top = v.curve.reduce((best, p) => (p.y > best.y ? p : best));
    expect(Math.abs(top.x - v.bestAngle)).toBeLessThanOrEqual(1);
    expect(v.curve.every((p) => p.y >= 0 && p.y <= 1 + 1e-9)).toBe(true);
  });

  test('the angle stays between 0 and 180; other data keeps the angle; Reset restores everything', () => {
    expect(after({ type: 'setAngle', angle: -20 }).angle).toBe(ANGLE_RANGE[0]);
    expect(after({ type: 'setAngle', angle: 999 }).angle).toBe(ANGLE_RANGE[1]);
    expect(after({ type: 'setAngle', angle: NaN }).angle).toBe(0);
    const state = after({ type: 'setAngle', angle: 70 }, { type: 'data', action: { type: 'setDataset', dataset: 'blobs' } });
    expect(state.angle).toBe(70);
    expect(view(state).dataCount).toBe(90);
    expect(reduce(state, { type: 'reset' })).toEqual(INITIAL);
    expect(after({ type: 'snapToBest' }).angle).toBe(Math.round(view(INITIAL).bestAngle));
  });

  test('round data has no clear best direction: the first direction holds only a little more than half', () => {
    const v = view(after({ type: 'data', action: { type: 'setDataset', dataset: 'blobs' } }));
    expect(v.bestShare).toBeGreaterThan(0.5);
    expect(v.bestShare).toBeLessThan(0.56);
  });

  test('all points at one place, or one point only: a message, and nothing is NaN (Review Focus 2)', () => {
    for (const points of [[{ x: 1, y: 1 }, { x: 5, y: 5 }].slice(0, 1), [{ x: 4, y: 4 }, { x: 4, y: 4 }]]) {
      const v = view(after({ type: 'data', action: { type: 'setCsv', csv: { points, names: ['a', 'b'] } } }));
      expect(v.message?.text).toContain('no spread');
      const numbers = [v.kept, v.lost, v.total, v.keptShare, v.bestAngle, v.bestShare, ...v.curve.map((p) => p.y), ...v.line.flatMap((p) => [p.x, p.y]), ...v.arrows.flatMap((arrow) => [arrow.to.x, arrow.to.y])];
      expect(numbers.every(Number.isFinite)).toBe(true);
      expect(v.keptShare).toBe(0);
    }
  });
});

describe('three numbers squeezed into fewer', () => {
  const ROWS = cloud3d.map((p) => [p.x, p.y, p.z]);
  const model = pca(ROWS);

  test('starts with 2 directions kept, which hold 99% of the spread', () => {
    const v = cloudView(CLOUD_INITIAL);
    expect(CLOUD_INITIAL.kept).toBe(2);
    expect(v.shares).toHaveLength(3);
    v.shares.forEach((share, i) => expect(share).toBeCloseTo(model.ratios[i], 12));
    expect(v.keptShare).toBeCloseTo(model.ratios[0] + model.ratios[1], 12);
    expect(v.keptShare).toBeGreaterThan(0.99);
    expect(v.bars).toHaveLength(3);
    expect(v.bars.map((bar) => Boolean(bar.faint))).toEqual([false, false, true]);
  });

  test('the flat picture has one point for every row: its place along the first and the second direction', () => {
    const v = cloudView(CLOUD_INITIAL);
    expect(v.flat).toHaveLength(80);
    const variance = (values: number[]) => values.reduce((sum, value) => sum + value * value, 0) / (values.length - 1);
    expect(variance(v.flat.map((p) => p.x))).toBeCloseTo(model.variances[0], 9);
    expect(variance(v.flat.map((p) => p.y))).toBeCloseTo(model.variances[1], 9);
  });

  test('the rebuilt points lie on the sheet, and the error is the spread that was dropped', () => {
    const two = cloudView(CLOUD_INITIAL);
    expect(two.rebuilt).toHaveLength(80);
    // on the sheet: seen from the mean, a rebuilt point has no part along the third direction
    const [nx, ny, nz] = model.components[2];
    for (const p of two.rebuilt) expect(nx * (p.x - model.mean[0]) + ny * (p.y - model.mean[1]) + nz * (p.z - model.mean[2])).toBeCloseTo(0, 9);
    // while the original points do stick out of it a little
    expect(Math.max(...two.original.map((p) => Math.abs(nx * (p.x - model.mean[0]) + ny * (p.y - model.mean[1]) + nz * (p.z - model.mean[2]))))).toBeGreaterThan(0.2);
    expect(two.error).toBeCloseTo((model.variances[2] * 79) / 80, 9);
    const one = cloudView(reduceCloud(CLOUD_INITIAL, { type: 'setKept', kept: 1 }));
    expect(one.error).toBeCloseTo(((model.variances[1] + model.variances[2]) * 79) / 80, 9);
    expect(cloudView(reduceCloud(CLOUD_INITIAL, { type: 'setKept', kept: 3 })).error).toBeCloseTo(0, 12);
    expect(one.bars.map((bar) => Boolean(bar.faint))).toEqual([false, true, true]);
  });

  test('the sheet is the flat surface through the mean that holds the first two directions', () => {
    const { sheet } = cloudView(CLOUD_INITIAL);
    const [nx, ny, nz] = model.components[2];
    const row = 3;
    const column = 7;
    const offset = nx * (sheet.x[column] - model.mean[0]) + ny * (sheet.y[row] - model.mean[1]) + nz * (sheet.z[row][column] - model.mean[2]);
    expect(offset).toBeCloseTo(0, 9);
    expect(sheet.z.flat().every(Number.isFinite)).toBe(true);
  });

  test('the number of kept directions stays between 1 and 3; Reset brings back 2', () => {
    expect(reduceCloud(CLOUD_INITIAL, { type: 'setKept', kept: 0 }).kept).toBe(KEPT_RANGE[0]);
    expect(reduceCloud(CLOUD_INITIAL, { type: 'setKept', kept: 9 }).kept).toBe(KEPT_RANGE[1]);
    expect(reduceCloud(CLOUD_INITIAL, { type: 'setKept', kept: NaN })).toEqual(CLOUD_INITIAL);
    expect(reduceCloud(reduceCloud(CLOUD_INITIAL, { type: 'setKept', kept: 1 }), { type: 'reset' })).toEqual(CLOUD_INITIAL);
  });
});
