import { describe, expect, test } from 'vitest';
import { CLUSTER_DATASETS } from '../../src/ml/clusterData';
import { nearestCentre } from '../../src/ml/kmeans';
import { INITIAL, K_RANGE, computeElbow, computeRun, reduce, view, type Action, type State } from '../../src/playgrounds/kmeansState';
import * as kmeans from '../../src/playgrounds/kmeansState';

function after(...actions: Action[]): State {
  return actions.reduce(reduce, INITIAL);
}
const show = (state: State) => view(state, computeRun(state), computeElbow(state));
const BLOBS = CLUSTER_DATASETS.blobs.points;

describe('the k-means playground', () => {
  test('starts on the three round groups with k = 3 and a random start, showing the finished run', () => {
    const v = show(INITIAL);
    expect(INITIAL).toMatchObject({ k: 3, init: 'random', seed: 1 });
    expect(v.dataCount).toBe(90);
    expect(v.points).toHaveLength(93); // the data points and then the three centres
    expect(v.step).toBe(v.lastStep);
    expect(v.isFinished).toBe(true);
    expect(v.inertia).toBeCloseTo(78.37, 1);
    expect(v.message).toBeNull();
  });

  test('at the start no point has a group; the centres carry a ring and can be told apart by colour and shape', () => {
    const v = show(after({ type: 'setStepIndex', i: 0 }));
    expect(v.phase).toBe('start');
    expect(v.points.slice(0, 90).every((p) => p.series === undefined && p.shape === 'circle')).toBe(true);
    const centres = v.points.slice(90);
    expect(centres.every((p) => p.ring === true)).toBe(true);
    expect(new Set(centres.map((p) => `${p.series}-${p.shape}`)).size).toBe(3);
    expect(v.stepText).toContain('centres are placed');
  });

  test('after the first step every point has the colour and shape of its closest centre', () => {
    const v = show(after({ type: 'setStepIndex', i: 1 }));
    expect(v.phase).toBe('assign');
    const centres = v.points.slice(90);
    v.points.slice(0, 90).forEach((p) => {
      const group = nearestCentre(p, centres);
      expect(p.series).toBe(centres[group].series);
      expect(p.shape).toBe(centres[group].shape);
    });
    expect(v.groupSizes.reduce((sum, n) => sum + n, 0)).toBe(90);
  });

  test('the tint behind the points shows which centre is closest at every place', () => {
    const v = show(after({ type: 'setStepIndex', i: 2 }));
    const centres = v.points.slice(90);
    const cells = v.regions.values.length;
    const middle = (index: number) => (10 * (index + 0.5)) / cells;
    for (const [row, column] of [[0, 0], [cells - 1, cells - 1], [10, 60], [70, 30]]) {
      expect(v.regions.values[row][column]).toBe(nearestCentre({ x: middle(column), y: middle(row) }, centres));
    }
  });

  test('the step texts say what happened, and the last one says that the run is finished', () => {
    expect(show(after({ type: 'setStepIndex', i: 1 })).stepText).toContain('closest centre');
    expect(show(after({ type: 'setStepIndex', i: 2 })).stepText).toContain('middle of its points');
    expect(show(INITIAL).stepText).toContain('Finished');
  });

  test('"new random start" tries other starting centres; the fourth start gets stuck in a worse answer and the view says so', () => {
    const fourth = after({ type: 'newStart' }, { type: 'newStart' }, { type: 'newStart' });
    expect(fourth.seed).toBe(4);
    const v = show(fourth);
    expect(v.inertia).toBeGreaterThan(500);
    expect(v.bestInertia).toBeCloseTo(78.37, 1);
    expect(v.isStuck).toBe(true);
    expect(show(INITIAL).isStuck).toBe(false);
  });

  test('the careful start (k-means++) does not get stuck with that seed', () => {
    const v = show(after({ type: 'newStart' }, { type: 'newStart' }, { type: 'newStart' }, { type: 'setInit', init: 'plusplus' }));
    expect(v.inertia).toBeCloseTo(78.37, 1);
  });

  test('a centre can be dragged to a new starting place: the run starts again from the centres shown', () => {
    const state = after({ type: 'moveCentre', index: 90, p: { x: 9, y: 9 } });
    expect(state.customCentres).toHaveLength(3);
    expect(state.customCentres![0]).toEqual({ x: 9, y: 9 });
    const v = show(state);
    expect(v.step).toBe(0); // shown from the start, so the learner can play it
    expect(v.points[90]).toMatchObject({ x: 9, y: 9 });
    expect(show(reduce(state, { type: 'setStepIndex', i: 999 })).isFinished).toBe(true);
    // a new random start, another k or other data forget the dragged centres
    expect(reduce(state, { type: 'newStart' }).customCentres).toBeNull();
    expect(reduce(state, { type: 'setK', k: 4 }).customCentres).toBeNull();
    expect(reduce(state, { type: 'data', action: { type: 'setDataset', dataset: 'moons' } }).customCentres).toBeNull();
  });

  test('dragging a data point moves the data; indexes outside change nothing', () => {
    const state = after({ type: 'data', action: { type: 'movePoint', index: 0, p: { x: 5, y: 5 } } });
    expect(show(state).points[0]).toMatchObject({ x: 5, y: 5 });
    expect(reduce(INITIAL, { type: 'moveCentre', index: 5, p: { x: 1, y: 1 } })).toBe(INITIAL);
    expect(reduce(INITIAL, { type: 'moveCentre', index: 93, p: { x: 1, y: 1 } })).toBe(INITIAL);
    expect(reduce(INITIAL, { type: 'moveCentre', index: 90, p: { x: NaN, y: 1 } })).toBe(INITIAL);
  });

  test('the elbow curve has one point for each k from 1 to 6 and marks the current k', () => {
    const v = show(INITIAL);
    expect(v.elbow.map((p) => p.x)).toEqual([1, 2, 3, 4, 5, 6]);
    expect(v.elbow[2].y).toBeCloseTo(78.37, 1);
    expect(v.elbowHead).toBe(2);
    expect(show(after({ type: 'setK', k: 5 })).elbowHead).toBe(4);
  });

  test('k stays between 1 and 6; a change of k, of the start or of the data shows the finished run again', () => {
    expect(after({ type: 'setK', k: 0 }).k).toBe(K_RANGE[0]);
    expect(after({ type: 'setK', k: 99 }).k).toBe(K_RANGE[1]);
    expect(after({ type: 'setK', k: NaN }).k).toBe(3);
    for (const action of [{ type: 'setK', k: 2 }, { type: 'setInit', init: 'plusplus' }, { type: 'newStart' }, { type: 'data', action: { type: 'addPoint', p: { x: 5, y: 5 } } }] as Action[]) {
      const v = show(after({ type: 'setStepIndex', i: 1 }, action));
      expect(v.step).toBe(v.lastStep);
    }
    expect(reduce(after({ type: 'setK', k: 5 }, { type: 'newStart' }), { type: 'reset' })).toEqual(INITIAL);
  });

  test('more groups than different points: the page says so and nothing is NaN', () => {
    const two = { points: [{ x: 1, y: 1 }, { x: 2, y: 5 }], names: ['a', 'b'] as [string, string] };
    const v = show(after({ type: 'data', action: { type: 'setCsv', csv: two } }, { type: 'setK', k: 5 }));
    expect(v.message?.text).toContain('only 2 different points');
    expect(v.points.every((p) => Number.isFinite(p.x) && Number.isFinite(p.y))).toBe(true);
    expect(Number.isFinite(v.inertia)).toBe(true);
    expect(v.elbow.every((p) => Number.isFinite(p.y))).toBe(true);
  });

  test('a centre that ends without points is reported, and nothing is NaN', () => {
    // a hand-made run: the second centre sits far away and no point is closest to it
    const points = BLOBS;
    const centres = [{ x: 5, y: 5 }, { x: 0, y: 0 }];
    const assignments = points.map(() => 0);
    const steps = [
      { phase: 'start' as const, centres, assignments: points.map(() => -1), inertia: 900 },
      { phase: 'assign' as const, centres, assignments, inertia: 900 }, // far above the 518 that good starts reach for two groups
    ];
    const state = after({ type: 'setK', k: 2 });
    const v = view(state, steps, computeElbow(state));
    expect(v.groupSizes).toEqual([90, 0]);
    expect(v.message?.text).toContain('A centre has no points');
    expect(view(reduce(state, { type: 'setStepIndex', i: 0 }), steps, computeElbow(state)).message).toBeNull(); // not before the first step
    expect(v.isStuck).toBe(true);
  });

  test('a file without one usable row leaves the built-in data in place', () => {
    const empty = { points: [{ x: NaN, y: NaN }], names: ['a', 'b'] as [string, string] };
    const v = show(after({ type: 'data', action: { type: 'setCsv', csv: empty } }));
    expect(v.dataCount).toBe(90);
    expect(v.message).toBeNull();
  });
});

describe('k-means: the "best of several starts" is never worse than the run on the screen', () => {
  test('blobs with 4 groups and the third random start', () => {
    const state = [{ type: 'setK', k: 4 }, { type: 'newStart' }, { type: 'newStart' }].reduce((s, action) => kmeans.reduce(s, action as kmeans.Action), kmeans.INITIAL);
    const v = kmeans.view(state);
    expect(v.bestInertia).toBeLessThanOrEqual(v.inertia + 1e-9);
    expect(v.isStuck).toBe(false);
  });

  test('for every data set, number of groups and ten starts', () => {
    for (const dataset of ['blobs', 'uneven', 'moons', 'rings', 'stretched'] as const) {
      for (let k = 1; k <= 6; k++) {
        let state = kmeans.reduce(kmeans.reduce(kmeans.INITIAL, { type: 'data', action: { type: 'setDataset', dataset } }), { type: 'setK', k });
        const elbow = kmeans.computeElbow(state);
        for (let start = 0; start < 10; start++) {
          const v = kmeans.view(state, kmeans.computeRun(state), elbow);
          expect(v.bestInertia, `${dataset} k ${k} start ${start}`).toBeLessThanOrEqual(v.inertia + 1e-9);
          state = kmeans.reduce(state, { type: 'newStart' });
        }
      }
    }
  });
});
