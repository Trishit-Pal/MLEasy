import { describe, expect, test } from 'vitest';
import { CLUSTER_DATASETS } from '../../src/ml/clusterData';
import { agglomerate, cutTree, type Merge } from '../../src/ml/hierarchical';
import { INITIAL, K_SLIDER_RANGE, computeMerges, reduce, view, type Action, type State } from '../../src/playgrounds/hierarchicalState';
import * as hierarchical from '../../src/playgrounds/hierarchicalState';

function after(...actions: Action[]): State {
  return actions.reduce(reduce, INITIAL);
}
const show = (state: State) => view(state, computeMerges(state));
const BLOBS = CLUSTER_DATASETS.blobs.points;

describe('the hierarchical clustering playground', () => {
  test('starts on the three round groups with average linkage, cut into 3 clusters', () => {
    const v = show(INITIAL);
    expect(INITIAL).toMatchObject({ linkage: 'average', clusters: 3 });
    expect(v.pointCount).toBe(90);
    expect(v.clusters).toBe(3);
    expect(v.step).toBe(87); // 87 joins have been made
    expect(v.lastStep).toBe(89);
    expect(v.sizes).toEqual([30, 30, 30]);
    expect(v.message).toBeNull();
  });

  test('the points carry the colour and shape of their cluster', () => {
    const v = show(INITIAL);
    const labels = cutTree(agglomerate(BLOBS, 'average'), 90, 3);
    const looks = v.points.map((p) => `${p.series}-${p.shape}`);
    expect(new Set(looks).size).toBe(3);
    BLOBS.forEach((_, i) => BLOBS.forEach((__, j) => expect(looks[i] === looks[j]).toBe(labels[i] === labels[j])));
  });

  test('at the very start every point is alone: no colours, and no join has been made', () => {
    const v = show(after({ type: 'setStep', step: 0 }));
    expect(v.clusters).toBe(90);
    expect(v.points.every((p) => p.series === undefined)).toBe(true);
    expect(v.lastDistance).toBeNull();
    expect(v.stepText).toContain('Every point is its own cluster');
  });

  test('after the first join the two closest points share a colour and carry a ring', () => {
    const v = show(after({ type: 'setStep', step: 1 }));
    const first = agglomerate(BLOBS, 'average')[0];
    const coloured = v.points.map((p, i) => (p.series !== undefined ? i : -1)).filter((i) => i >= 0);
    expect(coloured.sort((a, b) => a - b)).toEqual([first.a, first.b].sort((a, b) => a - b));
    expect(v.points[first.a].ring || v.points[first.b].ring).toBe(true);
    expect(v.lastDistance).toBeCloseTo(first.distance, 12);
  });

  test('with more than six clusters, only the six biggest clusters of two or more points get a colour', () => {
    const v = show(after({ type: 'setClusters', clusters: 20 }));
    const colours = new Set(v.points.map((p) => p.series).filter((series) => series !== undefined));
    expect(colours.size).toBeLessThanOrEqual(6);
    expect(colours.size).toBeGreaterThan(0);
  });

  test('the dendrogram has one bracket for every join; joins that are still to come are thin and plain', () => {
    const v = show(INITIAL);
    const brackets = v.dendrogram.filter((path) => path.id.startsWith('join-'));
    expect(brackets).toHaveLength(89);
    expect(brackets.filter((path) => path.thin)).toHaveLength(2); // the last two joins have not happened at 3 clusters
    expect(new Set(brackets.filter((path) => !path.thin).map((path) => path.series)).size).toBe(3);
    expect(brackets.every((path) => path.label === '')).toBe(true);
  });

  test('the cut line lies between the last join made and the next one', () => {
    const v = show(INITIAL);
    const cut = v.dendrogram.find((path) => path.id === 'cut')!;
    expect(cut.points[0].y).toBe(cut.points[1].y);
    expect(cut.points[0].y).toBeGreaterThan(v.lastDistance!);
    expect(cut.points[0].y).toBeLessThan(v.nextDistance!);
    expect(cut.label).toContain('3 clusters');
    expect(v.dendrogramTop).toBeGreaterThan(agglomerate(BLOBS, 'average').at(-1)!.distance);
  });

  test('the big jump before the last two joins shows that three clusters fit this data', () => {
    const v = show(INITIAL);
    expect(v.lastDistance).toBeCloseTo(1.78, 2);
    expect(v.nextDistance).toBeCloseTo(5.51, 2);
  });

  test('single linkage separates the two half moons; average linkage does not', () => {
    const moons = { type: 'data', action: { type: 'setDataset', dataset: 'moons' } } as const;
    const truth = CLUSTER_DATASETS.moons.truth;
    const agrees = (v: ReturnType<typeof show>) => {
      const same = v.points.filter((p, i) => (p.series === v.points[0].series) === (truth[i] === truth[0])).length;
      return same / truth.length;
    };
    expect(agrees(show(after(moons, { type: 'setLinkage', linkage: 'single' }, { type: 'setClusters', clusters: 2 })))).toBe(1);
    expect(agrees(show(after(moons, { type: 'setClusters', clusters: 2 })))).toBeLessThan(0.95);
  });

  test('the number of clusters stays between 1 and the number of points; the step counts the joins', () => {
    expect(show(after({ type: 'setClusters', clusters: 0 })).clusters).toBe(1);
    expect(show(after({ type: 'setClusters', clusters: 5000 })).clusters).toBe(90);
    expect(after({ type: 'setClusters', clusters: NaN })).toEqual(INITIAL);
    expect(show(after({ type: 'setStep', step: 89 })).clusters).toBe(1);
    expect(show(after({ type: 'setStep', step: 89 })).nextDistance).toBeNull();
    expect(show(after({ type: 'setStep', step: -5 })).clusters).toBe(90);
    expect(K_SLIDER_RANGE).toEqual([1, 10]);
  });

  test('other data keeps the chosen number of clusters; Reset restores everything', () => {
    const state = after({ type: 'setLinkage', linkage: 'ward' }, { type: 'setClusters', clusters: 2 }, { type: 'data', action: { type: 'setDataset', dataset: 'rings' } });
    expect(show(state).clusters).toBe(2);
    expect(show(state).pointCount).toBe(100);
    expect(reduce(state, { type: 'reset' })).toEqual(INITIAL);
    expect(after({ type: 'setLinkage', linkage: 'nonsense' as never }).linkage).toBe('average');
  });

  test('one point only: a message, an empty dendrogram, and nothing is NaN', () => {
    const one = { points: [{ x: 3, y: 4 }], names: ['a', 'b'] as [string, string] };
    const v = show(after({ type: 'data', action: { type: 'setCsv', csv: one } }));
    expect(v.message?.text).toBe('The method needs at least two points.');
    expect(v.dendrogram).toEqual([]);
    expect(v.clusters).toBe(1);
    expect(Number.isFinite(v.dendrogramTop)).toBe(true);
  });

  test('all the numbers handed to the page are finite, for every linkage and at both ends', () => {
    for (const linkage of ['single', 'complete', 'average', 'ward'] as const) {
      for (const clusters of [1, 2, 90]) {
        const v = show(after({ type: 'setLinkage', linkage }, { type: 'setClusters', clusters }));
        const numbers = [...v.dendrogram.flatMap((path) => path.points.flatMap((p) => [p.x, p.y])), v.dendrogramTop, ...v.sizes];
        expect(numbers.every(Number.isFinite), `${linkage} ${clusters}`).toBe(true);
      }
    }
  });
});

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
