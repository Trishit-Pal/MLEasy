// Tests for the findings of the Milestone 5 review. Each one failed before its fix.
import { describe, expect, test } from 'vitest';
import * as anomaly from '../../src/playgrounds/anomalyState';
import * as hierarchical from '../../src/playgrounds/hierarchicalState';
import * as kmeans from '../../src/playgrounds/kmeansState';
import { pathLength } from '../../src/ml/anomaly';
import { clusterLook } from '../../src/ml/clusterData';
import type { Merge } from '../../src/ml/hierarchical';

const membersOf = (merges: Merge[], n: number, id: number): number[] => (id < n ? [id] : [...membersOf(merges, n, merges[id - n].a), ...membersOf(merges, n, merges[id - n].b)]);

describe('hierarchical clustering: every join of the playback can be seen', () => {
  for (const dataset of ['blobs', 'moons'] as const) {
    const start = hierarchical.reduce(hierarchical.INITIAL, { type: 'data', action: { type: 'setDataset', dataset } });
    const merges = hierarchical.computeMerges(start);
    const n = merges.length + 1;
    const frames = Array.from({ length: n }, (_, step) => hierarchical.view(hierarchical.reduce(start, { type: 'setStep', step }), merges));

    test(`${dataset}: the smaller part of the last join always carries a ring, and its bracket is drawn thick`, () => {
      for (let step = 1; step < n; step++) {
        const last = merges[step - 1];
        const [partA, partB] = [membersOf(merges, n, last.a), membersOf(merges, n, last.b)];
        const smaller = partA.length <= partB.length ? partA : partB;
        const ringed = frames[step].points.map((p, i) => (p.ring ? i : -1)).filter((i) => i >= 0);
        expect(ringed.sort((a, b) => a - b), `join ${step}`).toEqual([...smaller].sort((a, b) => a - b));
        expect(frames[step].dendrogram.find((path) => path.id === `join-${step - 1}`)!.thin, `bracket of join ${step}`).toBeFalsy();
      }
    });

    test(`${dataset}: a cluster that was not part of the last join keeps its colour`, () => {
      let changed = 0;
      for (let step = 1; step < n; step++) {
        const last = merges[step - 1];
        const joined = new Set([...membersOf(merges, n, last.a), ...membersOf(merges, n, last.b)]);
        frames[step].points.forEach((p, i) => {
          const before = frames[step - 1].points[i];
          if (!joined.has(i) && p.series !== undefined && before.series !== undefined && p.series !== before.series) changed++;
        });
      }
      expect(changed).toBe(0);
    });

    test(`${dataset}: never more than six colours, and with six clusters or fewer every cluster has its own`, () => {
      for (let step = 0; step < n; step++) {
        const colours = new Set(frames[step].points.map((p) => p.series).filter((series) => series !== undefined));
        expect(colours.size).toBeLessThanOrEqual(6);
        if (frames[step].clusters <= 6) expect(colours.size).toBe(frames[step].clusters);
      }
    });
  }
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

describe('six clusters differ by shape, not only by colour', () => {
  test('the six looks have six different shapes, and none of them is the cross of "no cluster"', () => {
    const shapes = [0, 1, 2, 3, 4, 5].map((label) => clusterLook(label).shape);
    expect(new Set(shapes).size).toBe(6);
    expect(shapes).not.toContain('cross');
    expect(clusterLook(-1).shape).toBe('cross');
  });
});
