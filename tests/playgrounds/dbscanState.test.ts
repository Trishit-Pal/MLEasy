import { describe, expect, test } from 'vitest';
import { CLUSTER_DATASETS } from '../../src/ml/clusterData';
import { dbscan } from '../../src/ml/dbscan';
import { EPS_RANGE, INITIAL, MIN_POINTS_RANGE, computeRun, reduce, view, type Action, type State } from '../../src/playgrounds/dbscanState';

function after(...actions: Action[]): State {
  return actions.reduce(reduce, INITIAL);
}
const show = (state: State) => view(state, computeRun(state));
const MOONS = CLUSTER_DATASETS.moons.points;

describe('the DBSCAN playground', () => {
  test('starts on the two half moons with a radius of 1.1 and "at least 4 points": each moon is one cluster', () => {
    const v = show(INITIAL);
    expect(INITIAL).toMatchObject({ eps: 1.1, minPoints: 4 });
    expect(INITIAL.data.dataset).toBe('moons');
    expect(v.clusters).toBe(2);
    expect(v.sizes).toEqual([50, 50]);
    expect(v.noiseCount).toBe(0);
    expect(v.coreCount + v.borderCount).toBe(100);
    expect(v.step).toBe(v.lastStep);
    expect(v.message).toBeNull();
  });

  test('the finished picture: cluster colours, a ring on border points, crosses for noise', () => {
    const state = after({ type: 'setEps', eps: 0.7 });
    const v = show(state);
    const result = dbscan(MOONS, 0.7, 4);
    v.points.slice(0, 100).forEach((p, i) => {
      if (result.kinds[i] === 'noise') expect(p).toMatchObject({ shape: 'cross', series: undefined });
      else expect(p.series).toBe(result.labels[i] % 6);
      expect(Boolean(p.ring)).toBe(result.kinds[i] === 'border');
    });
    expect(v.noiseCount).toBe(6);
    expect(v.clusters).toBe(5);
  });

  test('the playback follows the order in which the points were reached; before the first step nothing is coloured', () => {
    const start = show(after({ type: 'setStepIndex', i: 0 }));
    expect(start.points.slice(0, 100).every((p) => p.series === undefined && p.shape === 'circle')).toBe(true);
    expect(start.stepText).toContain('No point has a cluster yet');

    const one = show(after({ type: 'setStepIndex', i: 1 }));
    const first = dbscan(MOONS, 1.1, 4).order[0];
    expect(one.points.filter((p) => p.series !== undefined)).toHaveLength(1);
    expect(one.points[first.point].series).toBe(0);
    expect(one.stepText).toContain('A new cluster starts');

    const two = show(after({ type: 'setStepIndex', i: 2 }));
    expect(two.stepText).toContain('joins cluster 1');
    expect(show(INITIAL).stepText).toContain('Finished: 2 clusters');
  });

  test('the probe: a circle of the chosen radius around it, and the number of data points inside', () => {
    const state = after({ type: 'moveProbe', p: { x: 3, y: 7 } });
    const v = show(state);
    expect(v.probeIndex).toBe(100);
    expect(v.points[100]).toMatchObject({ x: 3, y: 7 });
    const inside = MOONS.filter((p) => Math.hypot(p.x - 3, p.y - 7) <= 1.1).length;
    expect(v.probeCount).toBe(inside);
    expect(v.probeIsDense).toBe(inside + 1 >= 4); // a point here would count itself
    expect(v.probeCircle.length).toBeGreaterThan(30);
    v.probeCircle.forEach((p) => expect(Math.hypot(p.x - 3, p.y - 7)).toBeCloseTo(1.1, 9));
    expect(v.probeCircle[0]).toEqual(v.probeCircle[v.probeCircle.length - 1]); // a closed line
  });

  test('the curve of neighbour distances has one value for every point, sorted, with the radius drawn as a level line', () => {
    const v = show(INITIAL);
    expect(v.distanceCurve).toHaveLength(100);
    for (let i = 1; i < 100; i++) expect(v.distanceCurve[i].y).toBeGreaterThanOrEqual(v.distanceCurve[i - 1].y);
    expect(v.epsLine.map((p) => p.y)).toEqual([1.1, 1.1]);
    expect(v.distanceTop).toBeGreaterThan(v.distanceCurve[99].y);
    expect(v.distanceTop).toBeGreaterThan(1.1);
    expect(v.neighbourRank).toBe(3); // with "at least 4 points" a point needs 3 others within the radius
  });

  test('a radius that is too small makes everything noise, and the page says what to do', () => {
    const v = show(after({ type: 'setEps', eps: 0.1 }));
    expect(v.clusters).toBe(0);
    expect(v.noiseCount).toBe(100);
    expect(v.message?.text).toContain('everything is noise');
    expect(v.lastStep).toBe(0);
  });

  test('a radius that is too big puts everything in one cluster', () => {
    const v = show(after({ type: 'setEps', eps: 3 }));
    expect(v.clusters).toBe(1);
    expect(v.sizes).toEqual([100]);
  });

  test('on the data with strange points, the eight planted points are the noise', () => {
    const v = show(after({ type: 'data', action: { type: 'setDataset', dataset: 'withOutliers' } }, { type: 'setEps', eps: 1 }));
    const truth = CLUSTER_DATASETS.withOutliers.truth;
    const noise = v.points.slice(0, truth.length).map((p, i) => (p.shape === 'cross' ? i : -1)).filter((i) => i >= 0);
    expect(noise).toEqual(truth.map((t, i) => (t === -1 ? i : -1)).filter((i) => i >= 0));
    expect(v.sizes).toEqual([36, 36]);
  });

  test('the settings stay in range; a change shows the finished picture again; Reset restores everything', () => {
    expect(after({ type: 'setEps', eps: -1 }).eps).toBe(EPS_RANGE[0]);
    expect(after({ type: 'setEps', eps: 99 }).eps).toBe(EPS_RANGE[1]);
    expect(after({ type: 'setEps', eps: NaN }).eps).toBe(1.1);
    expect(after({ type: 'setMinPoints', minPoints: 0 }).minPoints).toBe(MIN_POINTS_RANGE[0]);
    expect(after({ type: 'setMinPoints', minPoints: 99 }).minPoints).toBe(MIN_POINTS_RANGE[1]);
    expect(after({ type: 'setMinPoints', minPoints: 4.6 }).minPoints).toBe(5);
    for (const action of [{ type: 'setEps', eps: 0.9 }, { type: 'setMinPoints', minPoints: 6 }, { type: 'data', action: { type: 'addPoint', p: { x: 5, y: 5 } } }] as Action[]) {
      const v = show(after({ type: 'setStepIndex', i: 1 }, action));
      expect(v.step).toBe(v.lastStep);
    }
    expect(show(after({ type: 'setStepIndex', i: 3 }, { type: 'moveProbe', p: { x: 1, y: 1 } })).step).toBe(3); // moving the probe keeps the step
    expect(reduce(after({ type: 'setEps', eps: 2 }, { type: 'moveProbe', p: { x: 1, y: 1 } }), { type: 'reset' })).toEqual(INITIAL);
  });

  test('dragging: data points move the data, the probe moves the probe, and it stays inside the graph', () => {
    expect(show(after({ type: 'data', action: { type: 'movePoint', index: 0, p: { x: 5, y: 5 } } })).points[0]).toMatchObject({ x: 5, y: 5 });
    expect(after({ type: 'moveProbe', p: { x: 99, y: -4 } }).probe).toEqual({ x: 10, y: 0 });
    expect(after({ type: 'moveProbe', p: { x: NaN, y: 1 } })).toEqual(INITIAL);
  });

  test('at every corner of the sliders all the numbers handed to the page are finite', () => {
    for (const eps of EPS_RANGE) for (const minPoints of MIN_POINTS_RANGE) {
      const v = show(after({ type: 'setEps', eps }, { type: 'setMinPoints', minPoints }));
      const numbers = [...v.points.flatMap((p) => [p.x, p.y]), ...v.distanceCurve.map((p) => p.y), ...v.probeCircle.flatMap((p) => [p.x, p.y]), v.distanceTop, v.probeCount, ...v.sizes];
      expect(numbers.every(Number.isFinite), `eps ${eps}, minPoints ${minPoints}`).toBe(true);
    }
  });
});
