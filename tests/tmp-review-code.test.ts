import { test } from 'vitest';
import { CLUSTER_DATASETS } from '../src/ml/clusterData';
import { isolationPath } from '../src/ml/anomaly';
import { short } from '../src/components/plot/format';
import * as hc from '../src/playgrounds/hierarchicalState';
import * as an from '../src/playgrounds/anomalyState';
import * as db from '../src/playgrounds/dbscanState';
import * as km from '../src/playgrounds/kmeansState';
import * as gm from '../src/playgrounds/gmmState';
import type { Point } from '../src/ml/linearRegression';

const log = (...args: unknown[]) => console.log(...args);
const csv = (points: Point[]) => ({ type: 'data' as const, action: { type: 'setCsv' as const, csv: { points, names: ['a', 'b'] as [string, string] } } });

test('hierarchical: frames of the playback in which the scatter graph does not change at all', () => {
  for (const dataset of ['blobs', 'moons', 'rings'] as const) {
    for (const linkage of ['average', 'single'] as const) {
      const base = { ...hc.INITIAL, linkage, data: { ...hc.INITIAL.data, dataset } };
      const merges = hc.computeMerges(base);
      let same = 0;
      let sameTree = 0;
      let jumps = 0;
      let previous = hc.view(hc.reduce(base, { type: 'setStep', step: 0 }), merges);
      for (let step = 1; step <= merges.length; step++) {
        const v = hc.view(hc.reduce(base, { type: 'setStep', step }), merges);
        const scatterSame = JSON.stringify(v.points) === JSON.stringify(previous.points);
        if (scatterSame) same++;
        const bracketsSame = JSON.stringify(v.dendrogram.slice(0, -1)) === JSON.stringify(previous.dendrogram.slice(0, -1));
        if (scatterSame && bracketsSame) sameTree++;
        // points that keep their cluster but change colour
        const recoloured = v.points.filter((p, i) => p.series !== undefined && previous.points[i].series !== undefined && p.series !== previous.points[i].series).length;
        if (recoloured > 0) jumps++;
        previous = v;
      }
      log('hc', dataset, linkage, 'joins:', merges.length, '| scatter identical to the frame before:', same, '| scatter AND brackets identical:', sameTree, '| frames where already-coloured points change colour:', jumps);
    }
  }
  // 20 points at two places, 3 clusters asked
  const dup: Point[] = [...Array.from({ length: 10 }, () => ({ x: 1, y: 1 })), ...Array.from({ length: 10 }, () => ({ x: 2, y: 3 }))];
  const v = hc.view(hc.reduce(hc.INITIAL, csv(dup)));
  log('hc 20 points at 2 places, 3 clusters: sizes', v.sizes.join(','), 'msg', v.message?.text);
});

test('anomaly default: cuts per tree at the default diamond', () => {
  const s = an.reduce(an.INITIAL, { type: 'setMethod', method: 'isolation' });
  const model = an.computeModel(s);
  const counts: number[] = [];
  let endsInCrowd = 0;
  for (const tree of model.forest!.trees) {
    counts.push(isolationPath(tree, s.probe).length);
    let node = tree;
    while (node.kind === 'split') node = (node.feature === 0 ? s.probe.x : s.probe.y) < node.value ? node.low : node.high;
    if (node.size > 1) endsInCrowd++;
  }
  const v = an.view(s, model);
  log('anomaly default probe', JSON.stringify(s.probe), 'cuts per tree: max', Math.max(...counts), 'mean', (counts.reduce((a, b) => a + b, 0) / counts.length).toFixed(2), '| readout average', short(v.cuts!.average), 'usual', short(v.cuts!.usual), '| trees whose last box still holds 2+ points:', endsInCrowd, 'of 100', '| tree 1 says', v.cuts!.inThisTree);
  // ties: data on a 3x3 grid repeated
  const grid: Point[] = Array.from({ length: 36 }, (_, i) => ({ x: 1 + (i % 6), y: 1 + Math.floor(i / 6) }));
  const sg = an.reduce(an.reduce(an.INITIAL, csv(grid)), { type: 'setShare', share: 0.1 });
  const vg = an.view(sg);
  const scores = an.computeModel(sg).scores;
  log('anomaly grid: flagged', vg.flaggedCount, 'threshold', short(vg.threshold!), 'points with score >= threshold', scores.filter((x) => x >= vg.threshold! - 1e-12).length);
});

test('dbscan / kmeans / gmm small extra checks', () => {
  // the "graph is full" note right after a big file
  const big: Point[] = Array.from({ length: 500 }, (_, i) => ({ x: i, y: Math.sin(i) * 100 }));
  const s = km.reduce(km.INITIAL, csv(big));
  log('kmeans after a 500-row file: points', km.view(s).dataCount, 'cap', km.POINT_CAP);
  // DBSCAN heading rank when minPoints = 1 and 2
  for (const minPoints of [1, 2, 3]) log('dbscan minPts', minPoints, 'rank', db.view(db.reduce(db.INITIAL, { type: 'setMinPoints', minPoints })).neighbourRank);
  // GMM: dead bell after many seeds on built-in data?
  let dead = 0;
  let origin = 0;
  for (const dataset of ['stripes', 'stretched', 'blobs', 'uneven', 'moons', 'rings'] as const) {
    for (let seed = 1; seed <= 40; seed++) {
      const st = { ...gm.INITIAL, data: { ...gm.INITIAL.data, dataset }, k: 5, seed };
      const end = gm.computeRun(st).at(-1)!;
      if (end.weights.some((w) => w < 0.005)) dead++;
      if (end.means.some((m) => Math.hypot(m.x, m.y) < 0.2)) origin++;
    }
  }
  log('gmm k=5, 6 datasets x 40 seeds: runs with a bell below 0.5%:', dead, '| with a bell at the origin:', origin, '| CLUSTER sizes', Object.values(CLUSTER_DATASETS).map((d) => d.points.length).join(','));
});
