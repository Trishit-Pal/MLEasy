import { describe, expect, test } from 'vitest';
import { CLUSTER_DATASETS } from '../../src/ml/clusterData';
import { mixtureDensity, responsibilitiesOf, runGmm } from '../../src/ml/gmm';
import { HILLS_GRID, INITIAL, K_RANGE, computeHills, computeKMeans, computeRun, reduce, view, type Action, type State } from '../../src/playgrounds/gmmState';

function after(...actions: Action[]): State {
  return actions.reduce(reduce, INITIAL);
}
const show = (state: State) => view(state, computeRun(state), computeKMeans(state));
const STRIPES = CLUSTER_DATASETS.stripes.points;
const TRUTH = CLUSTER_DATASETS.stripes.truth;
const sum = (values: number[]) => values.reduce((total, v) => total + v, 0);

describe('the Gaussian mixture playground', () => {
  test('starts on the two long groups that lie side by side, with 2 bells, showing the finished run', () => {
    const v = show(INITIAL);
    expect(INITIAL).toMatchObject({ k: 2, seed: 1, regions: 'mixture' });
    expect(INITIAL.data.dataset).toBe('stripes');
    expect(v.dataCount).toBe(100);
    expect(v.step).toBe(v.lastStep);
    expect(v.stepText).toContain('Finished');
    expect(v.shares).toHaveLength(2);
    expect(sum(v.shares)).toBeCloseTo(1, 9);
    expect(v.message).toBeNull();
  });

  test('the finished mixture puts every point with the group it was made from; k-means with the same start does not', () => {
    const v = show(INITIAL);
    const sameAsFirst = v.points.slice(0, 100).map((p) => p.series === v.points[0].series);
    expect(sameAsFirst).toEqual(TRUTH.map((t) => t === TRUTH[0]));

    const centres = computeKMeans(INITIAL);
    const nearer = STRIPES.map((p) => Math.hypot(p.x - centres[0].x, p.y - centres[0].y) <= Math.hypot(p.x - centres[1].x, p.y - centres[1].y));
    const agreeing = nearer.filter((isFirst, i) => isFirst === (TRUTH[i] === TRUTH[0])).length;
    expect(Math.max(agreeing, 100 - agreeing)).toBeLessThan(75);
  });

  test('at the start the points have no colour; the bells are circles of spread 1 and 2', () => {
    const v = show(after({ type: 'setStepIndex', i: 0 }));
    expect(v.phase).toBe('start');
    expect(v.points.slice(0, 100).every((p) => p.series === undefined)).toBe(true);
    expect(v.ellipses).toHaveLength(4);
    const middle = runGmm(STRIPES, 2, { seed: 1 })[0].means[0];
    v.ellipses[0].points.forEach((p) => expect(Math.hypot(p.x - middle.x, p.y - middle.y)).toBeCloseTo(1, 9));
    v.ellipses[1].points.forEach((p) => expect(Math.hypot(p.x - middle.x, p.y - middle.y)).toBeCloseTo(2, 9));
    expect(v.ellipses.filter((path) => path.thin)).toHaveLength(2);
    expect(v.ellipses.filter((path) => path.label !== '')).toHaveLength(1);
  });

  test('after an E step every point has the colour of the bell with its biggest share', () => {
    const v = show(after({ type: 'setStepIndex', i: 1 }));
    const step = runGmm(STRIPES, 2, { seed: 1 })[1];
    expect(v.phase).toBe('E');
    v.points.slice(0, 100).forEach((p, i) => expect(p.series).toBe(step.responsibilities[i].indexOf(Math.max(...step.responsibilities[i]))));
    expect(v.stepText).toContain('shared out');
    expect(show(after({ type: 'setStepIndex', i: 2 })).stepText).toContain('fitted');
  });

  test('a point that no bell holds to 90% carries a ring, and the view counts these points', () => {
    const state = after({ type: 'setStepIndex', i: 1 });
    const v = show(state);
    const step = runGmm(STRIPES, 2, { seed: 1 })[1];
    const unsure = step.responsibilities.map((row) => Math.max(...row) < 0.9);
    expect(v.points.slice(0, 100).map((p) => Boolean(p.ring))).toEqual(unsure);
    expect(v.unsureCount).toBe(unsure.filter(Boolean).length);
    expect(v.unsureCount).toBeGreaterThan(0);
  });

  test('the probe shows its shares for the bells, which add up to 1', () => {
    const state = after({ type: 'moveProbe', p: { x: 5, y: 5.5 } });
    const v = show(state);
    const end = runGmm(STRIPES, 2, { seed: 1 }).at(-1)!;
    expect(v.probeIndex).toBe(100);
    expect(v.points[100]).toMatchObject({ x: 5, y: 5.5, shape: 'diamond' });
    expect(v.probeShares).toEqual(responsibilitiesOf(end, { x: 5, y: 5.5 }));
    expect(sum(v.probeShares)).toBeCloseTo(1, 9);
    expect(after({ type: 'moveProbe', p: { x: -9, y: 99 } }).probe).toEqual({ x: 0, y: 10 });
    expect(after({ type: 'moveProbe', p: { x: NaN, y: 1 } })).toEqual(INITIAL);
  });

  test('the tint can show the regions of the mixture, the straight-bordered regions of k-means, or nothing', () => {
    const mixture = show(INITIAL).regions!;
    const kmeans = show(after({ type: 'setRegions', regions: 'kmeans' })).regions!;
    expect(show(after({ type: 'setRegions', regions: 'none' })).regions).toBeNull();
    const differing = mixture.values.flat().filter((value, i) => value !== kmeans.values.flat()[i]).length;
    expect(mixture.kind).toBe('classes');
    expect(mixture.values.flat().every((value) => value === 0 || value === 1)).toBe(true);
    expect(differing).toBeGreaterThan(500);
    expect(after({ type: 'setRegions', regions: 'nonsense' as never }).regions).toBe('mixture');
  });

  test('the log-likelihood curve has one point for the start and one for every round, and never falls', () => {
    const v = show(INITIAL);
    const rounds = runGmm(STRIPES, 2, { seed: 1 }).filter((step) => step.phase === 'M').length;
    expect(v.curve.map((p) => p.x)).toEqual(Array.from({ length: rounds + 1 }, (_, i) => i));
    for (let i = 1; i < v.curve.length; i++) expect(v.curve[i].y).toBeGreaterThanOrEqual(v.curve[i - 1].y - 1e-9);
    expect(v.curveHead).toBe(rounds);
    expect(show(after({ type: 'setStepIndex', i: 0 })).curveHead).toBe(0);
    expect(show(after({ type: 'setStepIndex', i: 1 })).curveHead).toBe(0); // the E step of round 1 has not fitted the bells yet
    expect(show(after({ type: 'setStepIndex', i: 2 })).curveHead).toBe(1);
    expect(v.curveDomain[0]).toBeLessThanOrEqual(v.curve[0].y);
    expect(v.curveDomain[1]).toBeGreaterThanOrEqual(v.curve[rounds].y);
  });

  test('k stays between 1 and 5; a new start, another k or other data show the finished run again; Reset restores everything', () => {
    expect(after({ type: 'setK', k: 0 }).k).toBe(K_RANGE[0]);
    expect(after({ type: 'setK', k: 50 }).k).toBe(K_RANGE[1]);
    expect(after({ type: 'setK', k: NaN }).k).toBe(2);
    expect(after({ type: 'newStart' }).seed).toBe(2);
    for (const action of [{ type: 'setK', k: 3 }, { type: 'newStart' }, { type: 'data', action: { type: 'setDataset', dataset: 'blobs' } }] as Action[]) {
      const v = show(after({ type: 'setStepIndex', i: 1 }, action));
      expect(v.step).toBe(v.lastStep);
    }
    expect(show(after({ type: 'setStepIndex', i: 3 }, { type: 'moveProbe', p: { x: 1, y: 1 } })).step).toBe(3);
    expect(reduce(after({ type: 'setK', k: 5 }, { type: 'newStart' }, { type: 'setRegions', regions: 'none' }), { type: 'reset' })).toEqual(INITIAL);
  });

  test('more bells than points: the page says so, and every number is finite', () => {
    const two = { points: [{ x: 1, y: 1 }, { x: 2, y: 5 }], names: ['a', 'b'] as [string, string] };
    const v = show(after({ type: 'data', action: { type: 'setCsv', csv: two } }, { type: 'setK', k: 4 }));
    expect(v.message?.text).toContain('only 2 points');
    expect(v.shares).toHaveLength(2);
    const numbers = [...v.shares, ...v.probeShares, ...v.ellipses.flatMap((path) => path.points.flatMap((p) => [p.x, p.y])), ...v.curve.map((p) => p.y), ...v.curveDomain, v.logLikelihood];
    expect(numbers.every(Number.isFinite)).toBe(true);
  });

  test('every dataset with 1 and with 5 bells: finite numbers at the start, in the middle and at the end', () => {
    for (const dataset of ['stripes', 'stretched', 'blobs', 'uneven', 'moons', 'rings'] as const) for (const k of K_RANGE) for (const i of [0, 3, 9999]) {
      const v = show(after({ type: 'data', action: { type: 'setDataset', dataset } }, { type: 'setK', k }, { type: 'setStepIndex', i }));
      const numbers = [...v.shares, ...v.probeShares, ...v.ellipses.flatMap((path) => path.points.flatMap((p) => [p.x, p.y])), ...v.curve.map((p) => p.y), v.logLikelihood];
      expect(numbers.every(Number.isFinite), `${dataset} k=${k} step ${i}`).toBe(true);
    }
  });
});

describe('the 3D picture: the mixture as hills', () => {
  test('the height over every place of the floor is the density of the finished mixture', () => {
    const run = computeRun(INITIAL);
    const hills = computeHills(run);
    const end = run.at(-1)!;
    expect(hills.x).toHaveLength(HILLS_GRID);
    expect(hills.z).toHaveLength(HILLS_GRID);
    expect(hills.z[7][12]).toBeCloseTo(mixtureDensity(end, { x: hills.x[12], y: hills.y[7] }), 12);
    expect(hills.z.flat().every((value) => Number.isFinite(value) && value >= 0)).toBe(true);
    expect(Math.max(...hills.z.flat())).toBeGreaterThan(0.02);
  });

  test('no data: a flat floor', () => {
    expect(computeHills([]).z.flat().every((value) => value === 0)).toBe(true);
  });
});
