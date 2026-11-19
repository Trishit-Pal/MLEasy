import { describe, expect, test } from 'vitest';
import { CLASS_DATASETS } from '../../src/ml/classData';
import { knnPredict } from '../../src/ml/knn';
import { INITIAL, K_RANGE, computeModel, reduce, view, type Action, type State } from '../../src/playgrounds/knnState';

function after(...actions: Action[]): State {
  return actions.reduce(reduce, INITIAL);
}
const show = (state: State) => view(state, computeModel(state));
const MOONS = CLASS_DATASETS.moons.points;

describe('the k-nearest neighbours playground', () => {
  test('starts on the two half moons with k = 5, straight-line distance and equal votes', () => {
    const v = show(INITIAL);
    expect(INITIAL).toMatchObject({ k: 5, metric: 'euclidean', weighted: false });
    expect(INITIAL.data.dataset).toBe('moons');
    expect(v.points).toHaveLength(MOONS.length + 1); // the data, and the new point
    expect(v.usedK).toBe(5);
    expect(v.message).toBeNull();
  });

  test('the coloured regions are the answers of the model for every small cell of the graph', () => {
    const v = show(INITIAL);
    const cells = v.regions!.values.length;
    const middle = (index: number) => (10 * (index + 0.5)) / cells;
    for (const [row, column] of [[0, 0], [cells - 1, cells - 1], [10, 30], [45, 20]]) {
      expect(v.regions!.values[row][column]).toBe(knnPredict(MOONS, { x: middle(column), y: middle(row) }, 5, 'euclidean', false)!.label);
    }
    expect(v.regions!.kind).toBe('classes');
  });

  test('the new point shows its k neighbours, the votes, and the winning group', () => {
    const v = show(after({ type: 'moveProbe', p: { x: 3, y: 6 } }));
    const expected = knnPredict(MOONS, { x: 3, y: 6 }, 5, 'euclidean', false)!;
    expect(v.neighbours).toEqual(expected.neighbours.map((index) => ({ x: MOONS[index].x, y: MOONS[index].y })));
    expect(v.neighbours).toHaveLength(5);
    expect(v.votes).toEqual(expected.votes);
    expect(v.probeLabel).toBe(expected.label);
    expect(v.votes!.reduce((sum, value) => sum + value, 0)).toBe(5);
  });

  test('k = 1 gets every training point right; a very large k gets fewer right', () => {
    const one = show(after({ type: 'setK', k: 1 }));
    const many = show(after({ type: 'setK', k: 25 }));
    expect(one.trainAccuracy).toBe(1);
    expect(many.trainAccuracy!).toBeLessThan(1);
  });

  test('the two accuracy curves have one value for every k from 1 to 25, all between 0 and 1', () => {
    const v = show(INITIAL);
    expect(v.curves!.seen.map((p) => p.x)).toEqual(Array.from({ length: 25 }, (_, i) => i + 1));
    expect(v.curves!.unseen).toHaveLength(25);
    for (const p of [...v.curves!.seen, ...v.curves!.unseen]) expect(p.y >= 0 && p.y <= 1).toBe(true);
    expect(v.curves!.seen[0].y).toBe(1); // k = 1: every point is its own nearest neighbour
    expect(v.curves!.unseen[0].y).toBeLessThanOrEqual(1);
  });

  test('the curves do not depend on the chosen k or on the place of the new point', () => {
    const base = show(INITIAL).curves;
    expect(show(after({ type: 'setK', k: 11 })).curves).toEqual(base);
    expect(show(after({ type: 'moveProbe', p: { x: 1, y: 1 } })).curves).toEqual(base);
    expect(show(after({ type: 'setMetric', metric: 'manhattan' })).curves).not.toEqual(base);
  });

  test('k stays between 1 and 25 and is a whole number; the new point stays on the graph', () => {
    expect(after({ type: 'setK', k: 0 }).k).toBe(K_RANGE[0]);
    expect(after({ type: 'setK', k: 99 }).k).toBe(K_RANGE[1]);
    expect(after({ type: 'setK', k: 6.4 }).k).toBe(6);
    expect(after({ type: 'setK', k: NaN }).k).toBe(5);
    expect(after({ type: 'moveProbe', p: { x: 99, y: -5 } }).probe).toEqual({ x: 10, y: 0 });
  });

  test('with fewer points than k, all the points are asked and the page says so', () => {
    const few = {
      points: [{ x: 1, y: 1, label: 0 }, { x: 2, y: 1, label: 0 }, { x: 8, y: 8, label: 1 }, { x: 9, y: 8, label: 1 }],
      names: ['a', 'b', 'c'] as [string, string, string],
      classNames: ['p', 'q'],
    };
    const v = show(after({ type: 'data', action: { type: 'setCsv', csv: few } }, { type: 'setK', k: 9 }));
    expect(v.usedK).toBe(4);
    expect(v.message?.text).toBe('There are only 4 points, so k = 4 is used.');
    expect(v.neighbours).toHaveLength(4);
    expect(v.curves).toBeNull(); // too few points to keep some aside
  });

  test('with examples of one group only there are no regions and no votes, and the page says what is missing', () => {
    const one = { points: [{ x: 1, y: 1, label: 0 }, { x: 2, y: 3, label: 0 }, { x: 3, y: 2, label: 0 }], names: ['a', 'b', 'c'] as [string, string, string], classNames: ['only'] };
    const v = show(after({ type: 'data', action: { type: 'setCsv', csv: one } }));
    expect(v.message?.text).toBe('The model needs examples of at least two groups.');
    expect(v.regions).toBeNull();
    expect(v.votes).toBeNull();
    expect(v.probeLabel).toBeNull();
    expect(v.neighbours).toEqual([]);
  });

  test('"closer neighbours count more" and the kind of distance change the answer near the border', () => {
    const plain = show(INITIAL).regions!.values.flat();
    const weighted = show(after({ type: 'setWeighted', weighted: true })).regions!.values.flat();
    const cityBlock = show(after({ type: 'setMetric', metric: 'manhattan' })).regions!.values.flat();
    expect(weighted.filter((label, i) => label !== plain[i]).length).toBeGreaterThan(0);
    expect(cityBlock.filter((label, i) => label !== plain[i]).length).toBeGreaterThan(0);
  });

  test('three groups work too, and reset brings back the first state', () => {
    const v = show(after({ type: 'data', action: { type: 'setDataset', dataset: 'three' } }));
    expect(new Set(v.regions!.values.flat())).toEqual(new Set([0, 1, 2]));
    expect(v.votes).toHaveLength(3);
    expect(reduce(after({ type: 'setK', k: 9 }, { type: 'setWeighted', weighted: true }), { type: 'reset' })).toEqual(INITIAL);
  });
});
