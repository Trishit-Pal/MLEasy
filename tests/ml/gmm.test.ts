import { describe, expect, test } from 'vitest';
import { CLUSTER_DATASETS, type ClusterDatasetId } from '../../src/ml/clusterData';
import { ellipseOf, gaussianDensity, meanLogLikelihood, mixtureDensity, responsibilitiesOf, runGmm, type Matrix2 } from '../../src/ml/gmm';
import type { Point } from '../../src/ml/linearRegression';
import fixture from '../fixtures/unsupervised.json';

const ROUND: Matrix2 = [[1, 0], [0, 1]];
const last = <T>(items: T[]) => items[items.length - 1];
const sum = (values: number[]) => values.reduce((total, v) => total + v, 0);

describe('one bell in two dimensions', () => {
  test('a round bell with a spread of 1: the height at the middle is 1 ÷ (2π), and it falls with the distance', () => {
    expect(gaussianDensity({ x: 3, y: 4 }, { x: 3, y: 4 }, ROUND)).toBeCloseTo(1 / (2 * Math.PI), 12);
    expect(gaussianDensity({ x: 4, y: 4 }, { x: 3, y: 4 }, ROUND)).toBeCloseTo(Math.exp(-0.5) / (2 * Math.PI), 12);
  });

  test('a bell that is twice as wide in one direction is half as high at the middle', () => {
    expect(gaussianDensity({ x: 0, y: 0 }, { x: 0, y: 0 }, [[4, 0], [0, 1]])).toBeCloseTo(1 / (4 * Math.PI), 12);
    // two steps to the right count like one step up
    expect(gaussianDensity({ x: 2, y: 0 }, { x: 0, y: 0 }, [[4, 0], [0, 1]])).toBeCloseTo(gaussianDensity({ x: 0, y: 1 }, { x: 0, y: 0 }, [[4, 0], [0, 1]]), 12);
  });

  test('a tilted bell is high along its long direction and low across it', () => {
    const tilted: Matrix2 = [[2, 1.5], [1.5, 2]];
    expect(gaussianDensity({ x: 1, y: 1 }, { x: 0, y: 0 }, tilted)).toBeGreaterThan(3 * gaussianDensity({ x: 1, y: -1 }, { x: 0, y: 0 }, tilted));
  });
});

describe('the shares of a point (its responsibilities)', () => {
  const model = { weights: [0.5, 0.5], means: [{ x: 0, y: 0 }, { x: 4, y: 0 }], covariances: [ROUND, ROUND] };

  test('they add up to 1; a point in the middle between two equal bells belongs half to each', () => {
    responsibilitiesOf(model, { x: 2, y: 0 }).forEach((share) => expect(share).toBeCloseTo(0.5, 12));
    expect(sum(responsibilitiesOf(model, { x: 0.7, y: 1.3 }))).toBeCloseTo(1, 12);
    expect(responsibilitiesOf(model, { x: 0, y: 0 })[0]).toBeGreaterThan(0.99);
  });

  test('a bigger share (weight) of a bell pulls the point towards it', () => {
    const uneven = { ...model, weights: [0.9, 0.1] };
    expect(responsibilitiesOf(uneven, { x: 2, y: 0 })[0]).toBeCloseTo(0.9, 12);
  });

  test('very far from every bell the shares are still numbers that add up to 1', () => {
    const shares = responsibilitiesOf(model, { x: 500, y: -500 });
    expect(shares.every(Number.isFinite)).toBe(true);
    expect(sum(shares)).toBeCloseTo(1, 9);
  });

  test('the density of the mixture is the weighted sum of the bells', () => {
    const p = { x: 1, y: 0.5 };
    expect(mixtureDensity(model, p)).toBeCloseTo(0.5 * gaussianDensity(p, model.means[0], ROUND) + 0.5 * gaussianDensity(p, model.means[1], ROUND), 14);
  });
});

describe('EM agrees with scikit-learn after the same number of rounds from the same start', () => {
  test.each(fixture.mixtures)('$dataset from the points $start', (expected) => {
    const points = CLUSTER_DATASETS[expected.dataset as ClusterDatasetId].points;
    const means = expected.start.map((i) => points[i]);
    for (const [count, reference] of Object.entries(expected.rounds)) {
      const model = last(runGmm(points, means.length, { means, seed: 1, maxRounds: Number(count), tolerance: 0 }));
      const digits = Number(count) > 20 ? 5 : 7;
      reference.weights.forEach((value, k) => expect(model.weights[k], `rounds ${count}, weight ${k}`).toBeCloseTo(value, digits));
      reference.means.forEach(([x, y], k) => {
        expect(model.means[k].x, `rounds ${count}`).toBeCloseTo(x, digits);
        expect(model.means[k].y, `rounds ${count}`).toBeCloseTo(y, digits);
      });
      reference.covariances.forEach((matrix, k) => matrix.forEach((row, i) => row.forEach((value, j) => expect(model.covariances[k][i][j], `rounds ${count}`).toBeCloseTo(value, digits))));
      expect(model.logLikelihood).toBeCloseTo(reference.meanLogLikelihood, digits);
      reference.responsibilities.forEach((row, i) => row.forEach((value, k) => expect(responsibilitiesOf(model, points[i])[k]).toBeCloseTo(value, digits)));
    }
  });
});

describe('the steps', () => {
  const points = CLUSTER_DATASETS.stretched.points;
  const steps = runGmm(points, 3, { means: [points[0], points[30], points[60]], seed: 1 });

  test('first the start (round bells of spread 1 on the starting points, equal shares), then E and M take turns', () => {
    expect(steps[0]).toMatchObject({ phase: 'start', weights: [1 / 3, 1 / 3, 1 / 3], means: [points[0], points[30], points[60]], covariances: [ROUND, ROUND, ROUND], responsibilities: [] });
    expect(steps.slice(1, 5).map((step) => step.phase)).toEqual(['E', 'M', 'E', 'M']);
    expect(last(steps).phase).toBe('M');
  });

  test('an E step changes the shares of the points and keeps the bells; an M step moves the bells and keeps the shares', () => {
    expect(steps[1].means).toEqual(steps[0].means);
    expect(steps[1].responsibilities).toHaveLength(points.length);
    expect(steps[2].responsibilities).toEqual(steps[1].responsibilities);
    expect(steps[2].means).not.toEqual(steps[1].means);
    steps[1].responsibilities.forEach((row) => expect(sum(row)).toBeCloseTo(1, 12));
  });

  test('the log-likelihood never falls from one round to the next', () => {
    for (const id of Object.keys(CLUSTER_DATASETS) as ClusterDatasetId[]) {
      for (const seed of [1, 2, 3]) {
        const values = runGmm(CLUSTER_DATASETS[id].points, 3, { seed }).filter((step) => step.phase !== 'E').map((step) => step.logLikelihood);
        for (let i = 1; i < values.length; i++) expect(values[i], `${id} seed ${seed} round ${i}`).toBeGreaterThanOrEqual(values[i - 1] - 1e-9);
      }
    }
  });

  test('the run stops by itself when a round improves almost nothing, and never runs longer than the limit', () => {
    const blobs = runGmm(CLUSTER_DATASETS.blobs.points, 3, { seed: 1 });
    expect(blobs.filter((step) => step.phase === 'M').length).toBeLessThan(100);
    expect(runGmm(CLUSTER_DATASETS.moons.points, 4, { seed: 1, maxRounds: 7, tolerance: 0 }).filter((step) => step.phase === 'M')).toHaveLength(7);
  });

  test('the same seed gives the same run; the starting means are points of the data', () => {
    expect(runGmm(points, 3, { seed: 4 })).toEqual(runGmm(points, 3, { seed: 4 }));
    expect(runGmm(points, 3, { seed: 4 })[0].means.every((mean) => points.some((p) => p.x === mean.x && p.y === mean.y))).toBe(true);
    expect(meanLogLikelihood(last(steps), points)).toBeCloseTo(last(steps).logLikelihood, 12);
  });
});

describe('edge cases (Review Focus 4)', () => {
  test('a bell that starts on a lonely point shrinks onto it, but its spread never reaches zero and nothing is NaN', () => {
    const group: Point[] = Array.from({ length: 20 }, (_, i) => ({ x: 2 + (i % 5) * 0.3, y: 2 + Math.floor(i / 5) * 0.3 }));
    const lonely = { x: 9, y: 9 };
    const steps = runGmm([...group, lonely], 2, { means: [group[0], lonely], seed: 1 });
    const end = last(steps);
    expect(end.covariances[1][0][0]).toBeGreaterThan(0);
    expect(end.covariances[1][0][0]).toBeLessThan(1e-3);
    for (const step of steps) {
      expect(Number.isFinite(step.logLikelihood)).toBe(true);
      expect([...step.weights, ...step.means.flatMap((m) => [m.x, m.y]), ...step.covariances.flat(2), ...step.responsibilities.flat()].every(Number.isFinite)).toBe(true);
    }
  });

  test('all points at the same place with three bells: finite numbers, and the run ends', () => {
    const same: Point[] = Array.from({ length: 8 }, () => ({ x: 4, y: 4 }));
    const steps = runGmm(same, 3, { seed: 1 });
    expect(steps.length).toBeLessThan(210);
    expect(steps.every((step) => Number.isFinite(step.logLikelihood) && step.weights.every(Number.isFinite))).toBe(true);
  });

  test('no points give no steps; k is brought into 1 to the number of points', () => {
    expect(runGmm([], 3, { seed: 1 })).toEqual([]);
    expect(runGmm(CLUSTER_DATASETS.blobs.points, 0, { seed: 1 })[0].means).toHaveLength(1);
    expect(runGmm(CLUSTER_DATASETS.blobs.points.slice(0, 2), 5, { seed: 1 })[0].means).toHaveLength(2);
    expect(runGmm(CLUSTER_DATASETS.blobs.points, NaN, { seed: 1 })[0].means).toHaveLength(1);
  });
});

describe('the line drawn around a bell', () => {
  test('a round bell: a circle with the radius "number of spreads"', () => {
    const circle = ellipseOf({ x: 5, y: 5 }, ROUND, 2);
    circle.forEach((p) => expect(Math.hypot(p.x - 5, p.y - 5)).toBeCloseTo(2, 9));
    expect(circle[0].x).toBeCloseTo(last(circle).x, 12);
    expect(circle[0].y).toBeCloseTo(last(circle).y, 12);
    expect(circle.length).toBeGreaterThan(30);
  });

  test('a wide bell: the line reaches 2 to the sides and 1 up and down', () => {
    const line = ellipseOf({ x: 0, y: 0 }, [[4, 0], [0, 1]], 1);
    expect(Math.max(...line.map((p) => p.x))).toBeCloseTo(2, 6);
    expect(Math.max(...line.map((p) => p.y))).toBeCloseTo(1, 2);
  });

  test('a tilted bell: the far end of the line lies along the long direction', () => {
    const line = ellipseOf({ x: 0, y: 0 }, [[2, 1], [1, 2]], 1); // spread 3 along (1, 1) and 1 across it
    const farthest = line.reduce((best, p) => (Math.hypot(p.x, p.y) > Math.hypot(best.x, best.y) ? p : best));
    expect(Math.hypot(farthest.x, farthest.y)).toBeCloseTo(Math.sqrt(3), 2);
    expect(Math.abs(farthest.x)).toBeCloseTo(Math.abs(farthest.y), 1);
    expect(farthest.x * farthest.y).toBeGreaterThan(0);
  });

  test('a spread of zero gives a line of finite points', () => {
    expect(ellipseOf({ x: 1, y: 1 }, [[0, 0], [0, 0]], 2).every((p) => Number.isFinite(p.x) && Number.isFinite(p.y))).toBe(true);
  });
});
