import { describe, expect, test } from 'vitest';
import { CLASS_DATASETS } from '../../src/ml/classData';
import {
  CLASS_SHAPES,
  INITIAL_DATA,
  centreOf,
  domainsOf,
  isNewDataAction,
  onGraph,
  pointsOf,
  reduceData,
  type DataAction,
  type DataState,
} from '../../src/playgrounds/classDataState';

function after(...actions: DataAction[]): DataState {
  return actions.reduce((state, action) => reduceData(state, action), INITIAL_DATA);
}

describe('the shared data of the classification playgrounds', () => {
  test('starts with the built-in "overlap" dataset', () => {
    expect(pointsOf(INITIAL_DATA)).toEqual(CLASS_DATASETS.overlap.points);
  });

  test('a clicked point gets the chosen class and is kept inside the graph', () => {
    const state = after({ type: 'setAddLabel', label: 1 }, { type: 'addPoint', p: { x: 42, y: -3 } });
    expect(pointsOf(state).at(-1)).toEqual({ x: 10, y: 0, label: 1 });
  });

  test('the class to add cannot be one the dataset does not have', () => {
    expect(after({ type: 'setAddLabel', label: 3 }).addLabel).toBe(0);
    expect(after({ type: 'setDataset', dataset: 'three' }, { type: 'setAddLabel', label: 2 }).addLabel).toBe(2);
  });

  test('adding stops at the cap', () => {
    let state = INITIAL_DATA;
    for (let i = 0; i < 300; i++) state = reduceData(state, { type: 'addPoint', p: { x: 5, y: 5 } }, 80);
    expect(pointsOf(state)).toHaveLength(80);
    expect(reduceData(state, { type: 'addPoint', p: { x: 1, y: 1 } }, 80)).toBe(state);
  });

  test('a dragged point moves and keeps its class; a wrong index changes nothing', () => {
    const state = after({ type: 'movePoint', index: 0, p: { x: 4, y: 4.5 } });
    expect(pointsOf(state)[0]).toEqual({ x: 4, y: 4.5, label: CLASS_DATASETS.overlap.points[0].label });
    expect(pointsOf(state)).toHaveLength(CLASS_DATASETS.overlap.points.length);
    expect(after({ type: 'movePoint', index: 999, p: { x: 1, y: 1 } })).toBe(INITIAL_DATA);
  });

  test('choosing another dataset forgets clicked points, moved points and the class to add', () => {
    const state = after(
      { type: 'setDataset', dataset: 'three' },
      { type: 'setAddLabel', label: 2 },
      { type: 'addPoint', p: { x: 1, y: 1 } },
      { type: 'movePoint', index: 0, p: { x: 2, y: 2 } },
      { type: 'setDataset', dataset: 'moons' },
    );
    expect(pointsOf(state)).toEqual(CLASS_DATASETS.moons.points);
    expect(state.addLabel).toBe(0);
  });

  test('an uploaded file replaces the built-in points until it is removed', () => {
    const csv = { points: [{ x: 100, y: 5, label: 0 }, { x: 300, y: 9, label: 1 }], names: ['height', 'age', 'kind'] as [string, string, string], classNames: ['a', 'b'] };
    const withFile = after({ type: 'addPoint', p: { x: 1, y: 1 } }, { type: 'setCsv', csv });
    expect(pointsOf(withFile)).toEqual(csv.points);
    expect(pointsOf(reduceData(withFile, { type: 'clearCsv' }))).toEqual(CLASS_DATASETS.overlap.points);
  });

  test('a file with more rows than the limit keeps rows from the whole file, so a file sorted by group keeps every group', () => {
    const points = Array.from({ length: 500 }, (_, i) => ({ x: i, y: i % 7, label: i < 300 ? 0 : 1 })); // sorted: 300 of one group, then 200 of the other
    const state = reduceData(INITIAL_DATA, { type: 'setCsv', csv: { points, names: ['a', 'b', 'c'], classNames: ['0', '1'] } }, 80);
    const kept = pointsOf(state);
    expect(kept).toHaveLength(80);
    expect(kept[0]).toEqual(points[0]);
    expect(kept.filter((p) => p.label === 1).length).toBeGreaterThan(20);
    expect(kept.map((p) => p.x)).toEqual([...kept.map((p) => p.x)].sort((a, b) => a - b)); // still in the order of the file
  });
});

describe('domainsOf: the axes for a set of labelled points', () => {
  test('built-in data uses the fixed 0 to 10 axes', () => {
    expect(domainsOf(INITIAL_DATA)).toEqual({ xDomain: [0, 10], yDomain: [0, 10] });
  });

  test('uploaded data gets padded axes that are never of zero width', () => {
    const csv = { points: [{ x: 100, y: 5, label: 0 }, { x: 300, y: 5, label: 1 }], names: ['a', 'b', 'c'] as [string, string, string], classNames: ['a', 'b'] };
    const { xDomain, yDomain } = domainsOf(reduceData(INITIAL_DATA, { type: 'setCsv', csv }));
    expect(xDomain[0]).toBeLessThan(100);
    expect(xDomain[1]).toBeGreaterThan(300);
    expect(yDomain[1] - yDomain[0]).toBeGreaterThan(0);
  });
});

describe('helpers that the classification playgrounds share', () => {
  const csv = { points: [{ x: 100, y: 5, label: 0 }, { x: 300, y: 9, label: 1 }], names: ['a', 'b', 'c'] as [string, string, string], classNames: ['a', 'b'] };
  const withFile = reduceData(INITIAL_DATA, { type: 'setCsv', csv });

  test('class k is drawn with shape k: circle, square, triangle, diamond', () => {
    expect(CLASS_SHAPES).toEqual(['circle', 'square', 'triangle', 'diamond']);
  });

  test('the centre of the graph: (5, 5) for built-in data, the middle of the padded axes for a file', () => {
    expect(centreOf(INITIAL_DATA)).toEqual({ x: 5, y: 5 });
    const { xDomain, yDomain } = domainsOf(withFile);
    expect(centreOf(withFile)).toEqual({ x: (xDomain[0] + xDomain[1]) / 2, y: (yDomain[0] + yDomain[1]) / 2 });
  });

  test('new data means another dataset, a file, or no file any more; points that are added or moved are not new data', () => {
    const yes: DataAction[] = [{ type: 'setDataset', dataset: 'moons' }, { type: 'setCsv', csv }, { type: 'setCsv', csv: null }, { type: 'clearCsv' }];
    const no: DataAction[] = [{ type: 'addPoint', p: { x: 1, y: 1 } }, { type: 'movePoint', index: 0, p: { x: 1, y: 1 } }, { type: 'setAddLabel', label: 1 }];
    for (const action of yes) expect(isNewDataAction(action)).toBe(true);
    for (const action of no) expect(isNewDataAction(action)).toBe(false);
  });

  test('a place is kept on the graph: each coordinate is clamped into its axis', () => {
    expect(onGraph(INITIAL_DATA, { x: 3, y: 7 })).toEqual({ x: 3, y: 7 });
    expect(onGraph(INITIAL_DATA, { x: -4, y: 12 })).toEqual({ x: 0, y: 10 });
    expect(onGraph(INITIAL_DATA, { x: NaN, y: 4 })).toEqual({ x: 0, y: 4 });
    const { xDomain } = domainsOf(withFile);
    expect(onGraph(withFile, { x: 1000, y: 7 })).toEqual({ x: xDomain[1], y: 7 });
  });
});
