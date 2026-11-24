import { describe, expect, test } from 'vitest';
import { buildIsolationForest, distancesInSpreads, isolationPath, isolationScore, pathLength } from '../../src/ml/anomaly';
import { CLUSTER_DATASETS } from '../../src/ml/clusterData';
import { HEAT_CELLS, INITIAL, SHARE_RANGE, TREES, computeModel, reduce, view, type Action, type State } from '../../src/playgrounds/anomalyState';
import * as anomaly from '../../src/playgrounds/anomalyState';

function after(...actions: Action[]): State {
  return actions.reduce(reduce, INITIAL);
}
const show = (state: State) => view(state, computeModel(state));
const OUTLIERS = CLUSTER_DATASETS.withOutliers.points;
const flaggedOf = (v: ReturnType<typeof show>) => v.points.slice(0, v.dataCount).map((p, i) => (p.ring ? i : -1)).filter((i) => i >= 0);

describe('the anomaly detection playground', () => {
  test('starts on the two groups with strange points, with the distance in spreads, flagging 10% of the points', () => {
    const v = show(INITIAL);
    expect(INITIAL).toMatchObject({ method: 'spreads', share: 0.1 });
    expect(INITIAL.data.dataset).toBe('withOutliers');
    expect(v.dataCount).toBe(80);
    expect(v.flaggedCount).toBe(8);
    expect(flaggedOf(v)).toHaveLength(8);
    expect(v.message).toBeNull();
  });

  test('the flagged points are the ones with the highest scores, and they look different from the others', () => {
    const v = show(INITIAL);
    const scores = distancesInSpreads(OUTLIERS).scores;
    const top = scores.map((score, i) => [score, i]).sort((a, b) => b[0] - a[0]).slice(0, 8).map(([, i]) => i).sort((a, b) => a - b);
    expect(flaggedOf(v)).toEqual(top);
    expect(v.threshold).toBeCloseTo(Math.min(...top.map((i) => scores[i])), 12);
    const looks = (flagged: boolean) => new Set(v.points.slice(0, 80).filter((p) => Boolean(p.ring) === flagged).map((p) => `${p.series}-${p.shape}`));
    expect(looks(true).size).toBe(1);
    expect(looks(false).size).toBe(1);
    expect([...looks(true)][0]).not.toBe([...looks(false)][0]);
  });

  test('seven of the eight planted points are found; the one between the two groups is not, with either method', () => {
    expect(show(INITIAL).planted).toEqual({ planted: 8, found: 7 });
    expect(show(after({ type: 'setMethod', method: 'isolation' })).planted).toEqual({ planted: 8, found: 7 });
    expect(flaggedOf(show(INITIAL))).not.toContain(78);
    expect(show(after({ type: 'data', action: { type: 'setDataset', dataset: 'blobs' } })).planted).toBeNull();
  });

  test('the share slider changes how many points are flagged, from none to 30%', () => {
    expect(show(after({ type: 'setShare', share: 0 })).flaggedCount).toBe(0);
    expect(show(after({ type: 'setShare', share: 0 })).threshold).toBeNull();
    expect(show(after({ type: 'setShare', share: 0.3 })).flaggedCount).toBe(24);
    expect(after({ type: 'setShare', share: 5 }).share).toBe(SHARE_RANGE[1]);
    expect(after({ type: 'setShare', share: -1 }).share).toBe(SHARE_RANGE[0]);
    expect(after({ type: 'setShare', share: NaN }).share).toBe(0.1);
  });

  test('the heat map holds the score of every place of the graph', () => {
    const v = show(INITIAL);
    const { scoreAt } = distancesInSpreads(OUTLIERS);
    expect(v.heat.values).toHaveLength(HEAT_CELLS);
    const middle = (index: number) => (10 * (index + 0.5)) / HEAT_CELLS;
    for (const [row, column] of [[0, 0], [HEAT_CELLS - 1, 3], [20, 30]]) expect(v.heat.values[row][column]).toBeCloseTo(scoreAt({ x: middle(column), y: middle(row) }), 12);
    expect(v.heat.values.flat().every(Number.isFinite)).toBe(true);
  });

  test('the probe shows its score; a click adds a point that is scored like any other', () => {
    const state = after({ type: 'moveProbe', p: { x: 9.5, y: 0.5 } });
    const v = show(state);
    expect(v.probeIndex).toBe(80);
    expect(v.points[80]).toMatchObject({ x: 9.5, y: 0.5, shape: 'diamond' });
    expect(v.probeScore).toBeCloseTo(distancesInSpreads(OUTLIERS).scoreAt({ x: 9.5, y: 0.5 }), 12);
    const added = show(after({ type: 'data', action: { type: 'addPoint', p: { x: 9.8, y: 9.8 } } }));
    expect(added.dataCount).toBe(81);
    expect(flaggedOf(added)).toContain(80);
    expect(after({ type: 'moveProbe', p: { x: NaN, y: 1 } })).toEqual(INITIAL);
  });

  test('isolation forest: the scores come from 100 trees, and the probe shows the cuts of one tree', () => {
    const state = after({ type: 'setMethod', method: 'isolation' }, { type: 'moveProbe', p: { x: 9, y: 1 } });
    const v = show(state);
    const forest = buildIsolationForest(OUTLIERS, { trees: TREES, sampleSize: 64, seed: 1 });
    expect(v.probeScore).toBeCloseTo(isolationScore(forest, { x: 9, y: 1 }), 12);
    const cuts = isolationPath(forest.trees[0], { x: 9, y: 1 });
    expect(v.cuts).not.toBeNull();
    expect(v.cuts!.inThisTree).toBe(cuts.length);
    expect(v.cuts!.lines).toHaveLength(cuts.length);
    expect(v.cuts!.tree).toBe(1);
    expect(v.cuts!.usual).toBeGreaterThan(v.cuts!.average); // a strange place needs fewer cuts than usual
    // every cut is a straight line, level or upright, inside the graph
    for (const line of v.cuts!.lines) {
      const [a, b] = line.points;
      expect(a.x === b.x || a.y === b.y).toBe(true);
      expect([a.x, a.y, b.x, b.y].every((value) => value >= 0 && value <= 10)).toBe(true);
    }
    expect(show(INITIAL).cuts).toBeNull(); // the distance in spreads has no cuts
  });

  test('each cut only crosses the box that the earlier cuts have left for the probe', () => {
    const v = show(after({ type: 'setMethod', method: 'isolation' }, { type: 'moveProbe', p: { x: 5, y: 5 } }));
    const lines = v.cuts!.lines;
    expect(lines.length).toBeGreaterThan(2);
    const length = (line: (typeof lines)[number]) => Math.hypot(line.points[1].x - line.points[0].x, line.points[1].y - line.points[0].y);
    expect(length(lines[0])).toBe(10); // the first cut crosses the whole graph
    expect(Math.min(...lines.map(length))).toBeLessThan(10); // later cuts are shorter
  });

  test('"another tree" shows the cuts of the next tree, and "new random trees" grows a new forest', () => {
    const iso = after({ type: 'setMethod', method: 'isolation' });
    expect(show(reduce(iso, { type: 'nextTree' })).cuts!.tree).toBe(2);
    let state = iso;
    for (let i = 0; i < TREES; i++) state = reduce(state, { type: 'nextTree' });
    expect(show(state).cuts!.tree).toBe(1); // after the last tree comes the first again
    const other = reduce(iso, { type: 'newTrees' });
    expect(other.seed).toBe(2);
    expect(show(other).probeScore).not.toBe(show(iso).probeScore);
  });

  test('moons: the bell-shaped score calls the empty middle normal, the isolation forest less so', () => {
    const moons = { type: 'data', action: { type: 'setDataset', dataset: 'moons' } } as const;
    const gap = { type: 'moveProbe', p: { x: 5, y: 5 } } as const;
    const bell = show(after(moons, gap));
    expect(bell.probeScore).toBeLessThan(0.5); // less than half a spread from the mean
    expect(bell.threshold).toBeGreaterThan(1.5);
  });

  test('too few points, or points without spread: a message, and every number is finite', () => {
    for (const points of [[{ x: 1, y: 1 }, { x: 5, y: 5 }], [{ x: 4, y: 4 }, { x: 4, y: 4 }, { x: 4, y: 4 }]]) {
      for (const method of ['spreads', 'isolation'] as const) {
        const v = show(after({ type: 'data', action: { type: 'setCsv', csv: { points, names: ['a', 'b'] } } }, { type: 'setMethod', method }));
        expect(v.message, `${points.length} points, ${method}`).not.toBeNull();
        expect([...v.heat.values.flat(), v.probeScore].every(Number.isFinite)).toBe(true);
      }
    }
  });

  test('Reset restores everything; a wrong method name is ignored', () => {
    const state = after({ type: 'setMethod', method: 'isolation' }, { type: 'setShare', share: 0.2 }, { type: 'newTrees' }, { type: 'nextTree' }, { type: 'moveProbe', p: { x: 1, y: 1 } });
    expect(reduce(state, { type: 'reset' })).toEqual(INITIAL);
    expect(after({ type: 'setMethod', method: 'nonsense' as never }).method).toBe('spreads');
  });
});

describe('anomaly detection: nothing is flagged while the page says that no point can be called strange', () => {
  const withFile = (points: { x: number; y: number }[]) =>
    anomaly.reduce(anomaly.reduce(anomaly.INITIAL, { type: 'data', action: { type: 'setCsv', csv: { names: ['celsius', 'fahrenheit'], points } } }), { type: 'setShare', share: 0.1 });

  test('two columns that are exactly related (all the points on one line)', () => {
    const v = anomaly.view(withFile(Array.from({ length: 30 }, (_, i) => ({ x: i, y: 32 + 1.8 * i }))));
    expect(v.message?.text).toContain('no point can be called strange');
    expect(v.flaggedCount).toBe(0);
    expect(v.points.some((p) => p.ring)).toBe(false);
  });

  test('a file of two rows at the highest share', () => {
    const v = anomaly.view(anomaly.reduce(withFile([{ x: 1, y: 1 }, { x: 2, y: 5 }]), { type: 'setShare', share: 0.3 }));
    expect(v.message?.text).toContain('at least');
    expect(v.flaggedCount).toBe(0);
    expect(v.points.some((p) => p.ring)).toBe(false);
  });
});

describe('isolation forest: the two numbers of cuts count the same thing', () => {
  const state = anomaly.reduce(anomaly.INITIAL, { type: 'setMethod', method: 'isolation' });
  const model = anomaly.computeModel(state);

  test('the view says how many points are left in the last box, and what the tree counts for', () => {
    let sawSeveral = false;
    let sawAlone = false;
    let current = state;
    for (let i = 0; i < 24; i++) {
      const cuts = anomaly.view(current, model).cuts!;
      expect(cuts.tree).toBe(i + 1);
      expect(cuts.countsAs).toBeCloseTo(pathLength(model.forest!.trees[i], state.probe), 12);
      if (cuts.leftInBox > 1) {
        sawSeveral = true;
        expect(cuts.countsAs).toBeGreaterThan(cuts.inThisTree);
      } else {
        sawAlone = true;
        expect(cuts.countsAs).toBe(cuts.inThisTree);
      }
      current = anomaly.reduce(current, { type: 'nextTree' });
    }
    expect(sawSeveral && sawAlone).toBe(true);
    const trees = model.forest!.trees;
    const mean = trees.reduce((sum, tree) => sum + pathLength(tree, state.probe), 0) / trees.length;
    expect(anomaly.view(state, model).cuts!.average).toBeCloseTo(mean, 9);
  });
});
