import { describe, expect, test } from 'vitest';
import { classColor } from '../../src/components/plot/colors';
import { kMeans, nearestMean, type Labelled } from '../../src/ml/simpleModels';
import { INITIAL, X_DOMAIN, Y_DOMAIN, reduce, view, type Action, type State } from '../../src/playgrounds/introState';

function after(...actions: Action[]): State {
  return actions.reduce(reduce, INITIAL);
}

const GROUPS: Labelled[] = [
  { x: 1, y: 1, label: 0 },
  { x: 3, y: 3, label: 0 },
  { x: 5, y: 4, label: 1 },
  { x: 7, y: 6, label: 1 },
];

describe('nearest-mean classifier', () => {
  const model = nearestMean(GROUPS)!;

  test('the centre of each group is the average of its points', () => {
    expect(model.means).toEqual([{ x: 2, y: 2 }, { x: 6, y: 5 }]);
  });

  test('a new point gets the group whose centre is closest', () => {
    expect(model.predict({ x: 3, y: 3 })).toBe(0);
    expect(model.predict({ x: 5.5, y: 5 })).toBe(1);
  });

  test('a group without points cannot be learned', () => {
    expect(nearestMean([{ x: 1, y: 1, label: 0 }])).toBeNull();
    expect(nearestMean([])).toBeNull();
  });
});

describe('k-means clustering', () => {
  const points = [
    { x: 1, y: 1 }, { x: 1.2, y: 0.8 }, { x: 0.8, y: 1.1 },
    { x: 8, y: 8 }, { x: 8.3, y: 7.9 }, { x: 7.8, y: 8.2 },
  ];
  const run = kMeans(points, 2, 1);

  test('finds the two obvious groups', () => {
    const last = run[run.length - 1];
    expect(new Set(last.assignments.slice(0, 3)).size).toBe(1);
    expect(new Set(last.assignments.slice(3)).size).toBe(1);
    expect(last.assignments[0]).not.toBe(last.assignments[3]);
  });

  test('every point belongs to the group with the closest centre, at every step', () => {
    for (const step of run) {
      points.forEach((p, i) => {
        const distances = step.centres.map((c) => Math.hypot(p.x - c.x, p.y - c.y));
        expect(distances[step.assignments[i]]).toBe(Math.min(...distances));
      });
    }
  });

  test('stops when nothing changes any more, and never runs for ever', () => {
    expect(run.length).toBeGreaterThanOrEqual(2);
    expect(run.length).toBeLessThanOrEqual(30);
    const [beforeLast, last] = run.slice(-2);
    expect(last.assignments).toEqual(beforeLast.assignments);
  });

  test('the same seed gives the same run', () => {
    expect(kMeans(points, 2, 1)).toEqual(run);
  });

  test('asking for more groups than points uses one group per point, and no points gives no steps', () => {
    const tiny = kMeans(points.slice(0, 2), 5, 1);
    expect(tiny[0].centres).toHaveLength(2);
    expect(kMeans([], 3, 1)).toEqual([]);
  });

  test('all the centres are always finite numbers', () => {
    for (const step of kMeans(points, 4, 3)) expect(step.centres.every((c) => Number.isFinite(c.x) && Number.isFinite(c.y))).toBe(true);
  });
});

describe('colours for groups', () => {
  test('each group has its own colour, with values from 0 to 255', () => {
    const colours = [0, 1, 2, 3].map((i) => classColor(i).join(','));
    expect(new Set(colours).size).toBe(4);
    for (const channel of classColor(2)) expect(channel >= 0 && channel <= 255).toBe(true);
  });

  test('a group number past the palette wraps around instead of failing', () => {
    expect(classColor(6)).toEqual(classColor(0));
    expect(classColor(-1)).toEqual(classColor(0));
  });
});

describe('the "what is machine learning" playground', () => {
  test('starts with "predict a number": points, a fitted line and a prediction for the chosen input', () => {
    const v = view(INITIAL);
    expect(INITIAL.mode).toBe('number');
    expect(v.points.length).toBeGreaterThan(10);
    expect(v.line).not.toBeNull();
    expect(v.prediction).toBeCloseTo(v.line!.w * INITIAL.probe.x + v.line!.b, 12);
  });

  test('"choose a group" colours the whole graph by the group a point there would get', () => {
    const v = view(after({ type: 'setMode', mode: 'group' }));
    expect(v.regions).not.toBeNull();
    expect(new Set(v.regions!.values.flat())).toEqual(new Set([0, 1]));
    expect(v.means).toHaveLength(2);
    expect([0, 1]).toContain(v.predictedGroup);
  });

  test('moving the test point across the border changes its group', () => {
    const nearA = view(after({ type: 'setMode', mode: 'group' }, { type: 'moveProbe', p: { x: 2, y: 2 } }));
    const nearB = view(after({ type: 'setMode', mode: 'group' }, { type: 'moveProbe', p: { x: 8, y: 7 } }));
    expect(nearA.predictedGroup).not.toBe(nearB.predictedGroup);
  });

  test('"find groups" has no labels, and shows k-means one step at a time', () => {
    const state = after({ type: 'setMode', mode: 'clusters' });
    const first = view({ ...state, step: 0 });
    const last = view(state);
    expect(last.lastStep).toBeGreaterThanOrEqual(1);
    expect(last.step).toBe(last.lastStep);
    expect(first.step).toBe(0);
    expect(last.centres).toHaveLength(state.k);
    expect(last.points.every((p) => p.series !== undefined && p.series < state.k)).toBe(true);
  });

  test('the number of groups to find stays between 2 and 4', () => {
    expect(after({ type: 'setK', k: 1 }).k).toBe(2);
    expect(after({ type: 'setK', k: 9 }).k).toBe(4);
    expect(view(after({ type: 'setMode', mode: 'clusters' }, { type: 'setK', k: 4 })).centres).toHaveLength(4);
  });

  test('a clicked point is added in every mode, the test point stays on the graph, and there is a limit', () => {
    expect(view(after({ type: 'addPoint', p: { x: 5, y: 5 } })).points.length).toBe(view(INITIAL).points.length + 1);
    expect(after({ type: 'moveProbe', p: { x: 99, y: -99 } }).probe).toEqual({ x: X_DOMAIN[1], y: Y_DOMAIN[0] });
    let state = INITIAL;
    for (let i = 0; i < 300; i++) state = reduce(state, { type: 'addPoint', p: { x: 1 + (i % 7), y: 2 } });
    expect(state.added.length).toBeLessThanOrEqual(100);
  });

  test('changing the mode keeps the step inside the new run, and reset brings back the first state', () => {
    const v = view(after({ type: 'setMode', mode: 'clusters' }, { type: 'setStep', step: 999 }));
    expect(v.step).toBe(v.lastStep);
    expect(reduce(after({ type: 'setMode', mode: 'group' }, { type: 'addPoint', p: { x: 1, y: 1 } }), { type: 'reset' })).toEqual(INITIAL);
  });
});
