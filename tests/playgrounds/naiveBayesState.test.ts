import { describe, expect, test } from 'vitest';
import { CLASS_DATASETS } from '../../src/ml/classData';
import { fitGaussianNB } from '../../src/ml/naiveBayes';
import { INITIAL, computeModel, reduce, view, type Action, type State } from '../../src/playgrounds/naiveBayesState';

function after(...actions: Action[]): State {
  return actions.reduce(reduce, INITIAL);
}
const show = (state: State) => view(state, computeModel(state));
const OVERLAP = CLASS_DATASETS.overlap.points;
const sum = (values: number[]) => values.reduce((total, v) => total + v, 0);

describe('the naive Bayes playground', () => {
  test('starts on the two overlapping groups, with the new point in the middle', () => {
    const v = show(INITIAL);
    expect(INITIAL.data.dataset).toBe('overlap');
    expect(v.points).toHaveLength(OVERLAP.length + 1);
    expect(v.message).toBeNull();
    expect(v.accuracy!).toBeCloseTo(0.95, 9);
  });

  test('the table lists what the model learned for each group: share, centre and spread of both inputs', () => {
    const v = show(INITIAL);
    const model = fitGaussianNB(OVERLAP)!;
    expect(v.groups).toHaveLength(2);
    v.groups.forEach((group, k) => {
      expect(group.prior).toBe(model.priors[k]);
      expect(group.mean).toEqual(model.means[k]);
      expect(group.spread.x).toBeCloseTo(Math.sqrt(model.variances[k].x), 12);
      expect(group.spread.y).toBeCloseTo(Math.sqrt(model.variances[k].y), 12);
    });
  });

  test('the calculation for the new point: three numbers per group, their product, and the chances that add up to 1', () => {
    const v = show(after({ type: 'moveProbe', p: { x: 4, y: 4 } }));
    const model = fitGaussianNB(OVERLAP)!;
    const chances = model.chances({ x: 4, y: 4 });
    expect(v.rows).toHaveLength(2);
    v.rows!.forEach((row, k) => {
      expect(row.product).toBeCloseTo(row.prior * row.fitX * row.fitY, 15);
      expect(row.chance).toBeCloseTo(chances[k], 12);
    });
    expect(sum(v.rows!.map((row) => row.chance))).toBeCloseTo(1, 12);
    expect(v.probeLabel).toBe(model.predict({ x: 4, y: 4 }));
  });

  test('the regions show the group with the highest chance at every place', () => {
    const v = show(INITIAL);
    const model = fitGaussianNB(OVERLAP)!;
    const cells = v.regions!.values.length;
    const middle = (index: number) => (10 * (index + 0.5)) / cells;
    for (const [row, column] of [[0, 0], [cells - 1, cells - 1], [20, 60], [60, 20]]) {
      expect(v.regions!.values[row][column]).toBe(model.predict({ x: middle(column), y: middle(row) }));
    }
  });

  test('each input has one bell curve per group: highest at the centre of the group, never negative', () => {
    const v = show(INITIAL);
    expect(v.bells!.first).toHaveLength(2);
    expect(v.bells!.second).toHaveLength(2);
    v.bells!.first.forEach((curve, k) => {
      const peak = curve.reduce((best, p) => (p.y > best.y ? p : best));
      expect(Math.abs(peak.x - v.groups[k].mean.x)).toBeLessThan(0.1);
      expect(curve.every((p) => p.y >= 0 && Number.isFinite(p.y))).toBe(true);
    });
    expect(v.bells!.top).toBeGreaterThan(0);
  });

  test('the 3D hills are the share of a group times its two bell curves, the higher of the groups at each place', () => {
    const v = show(INITIAL);
    const model = fitGaussianNB(OVERLAP)!;
    const { x, y, z, points } = v.surface;
    const parts = model.parts({ x: x[7], y: y[3] });
    expect(z[3][7]).toBeCloseTo(Math.max(...parts.map((part) => part.prior * part.fitX * part.fitY)), 12);
    expect(z.flat().every((value) => Number.isFinite(value) && value >= 0)).toBe(true);
    expect(points).toHaveLength(OVERLAP.length);
    expect(points.every((p) => p.z === 0)).toBe(true);
  });

  test('the new point stays on the graph; moving it does not change the model', () => {
    expect(after({ type: 'moveProbe', p: { x: -3, y: 30 } }).probe).toEqual({ x: 0, y: 10 });
    const moved = after({ type: 'moveProbe', p: { x: 1, y: 1 } });
    expect(computeModel(moved).regions).toEqual(computeModel(INITIAL).regions);
  });

  test('three groups give three rows and three bell curves per input', () => {
    const v = show(after({ type: 'data', action: { type: 'setDataset', dataset: 'three' } }));
    expect(v.rows).toHaveLength(3);
    expect(v.bells!.first).toHaveLength(3);
    expect(new Set(v.regions!.values.flat())).toEqual(new Set([0, 1, 2]));
  });

  test('a group with a single point, and a group in one vertical line: every number on the page is finite', () => {
    const odd = {
      points: [{ x: 1, y: 1, label: 0 }, { x: 5, y: 2, label: 1 }, { x: 5, y: 4, label: 1 }, { x: 5, y: 6, label: 1 }],
      names: ['a', 'b', 'c'] as [string, string, string],
      classNames: ['one', 'line'],
    };
    const v = show(after({ type: 'data', action: { type: 'setCsv', csv: odd } }, { type: 'moveProbe', p: { x: 3, y: 3 } }));
    const numbers = [
      ...v.rows!.flatMap((row) => [row.prior, row.fitX, row.fitY, row.product, row.chance]),
      ...v.groups.flatMap((group) => [group.prior, group.mean.x, group.mean.y, group.spread.x, group.spread.y]),
      ...v.bells!.first.flat().map((p) => p.y),
      ...v.bells!.second.flat().map((p) => p.y),
      v.bells!.top,
      ...v.surface.z.flat(),
    ];
    expect(numbers.every(Number.isFinite)).toBe(true);
    expect(sum(v.rows!.map((row) => row.chance))).toBeCloseTo(1, 9);
  });

  test('with examples of one group only there is no model, and the page says what is missing', () => {
    const one = { points: [{ x: 1, y: 1, label: 0 }, { x: 2, y: 3, label: 0 }], names: ['a', 'b', 'c'] as [string, string, string], classNames: ['only'] };
    const v = show(after({ type: 'data', action: { type: 'setCsv', csv: one } }));
    expect(v.message?.text).toBe('The model needs examples of at least two groups.');
    expect(v.regions).toBeNull();
    expect(v.rows).toBeNull();
    expect(v.bells).toBeNull();
    expect(v.groups).toEqual([]);
    expect(v.probeLabel).toBeNull();
    expect(v.surface.z.flat().every(Number.isFinite)).toBe(true);
    expect(reduce(after({ type: 'moveProbe', p: { x: 1, y: 1 } }), { type: 'reset' })).toEqual(INITIAL);
  });
});
