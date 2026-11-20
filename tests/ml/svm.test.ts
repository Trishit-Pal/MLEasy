import { describe, expect, test } from 'vitest';
import { CLASS_DATASETS, type ClassDatasetId, type Labelled } from '../../src/ml/classData';
import { fitSvm, type Kernel } from '../../src/ml/svm';
import fixture from '../fixtures/classification.json';

const axis = fixture.svm.gridAxis;
const accuracy = (points: Labelled[], predict: (p: Labelled) => number) => points.filter((p) => predict(p) === p.label).length / points.length;

describe('agreement with scikit-learn (SVC) on a 40 x 40 grid', () => {
  test.each(fixture.svm.cases.map((c) => [`${c.dataset}, ${c.kernel}, C = ${c.C}${'gamma' in c ? `, gamma = ${c.gamma}` : ''}`, c] as const))('%s', (_, expected) => {
    const points = CLASS_DATASETS[expected.dataset as ClassDatasetId].points;
    const gamma = 'gamma' in expected ? (expected.gamma as number) : 1;
    const model = fitSvm(points, expected.kernel as Kernel, expected.C, gamma)!;
    expect(model.converged).toBe(true);

    const ours = axis.flatMap((y) => axis.map((x) => model.predict({ x, y })));
    const same = ours.filter((label, i) => label === expected.grid[i]).length / ours.length;
    expect(same).toBeGreaterThanOrEqual(0.99);

    expect(Math.abs(model.supportVectors.length - expected.supportVectors)).toBeLessThanOrEqual(1);
    expect(accuracy(points, model.predict)).toBeCloseTo(expected.accuracy, 2);

    if ('w' in expected && expected.dataset !== 'circles') {
      // for a linear model the line itself can be compared (not for the ring: there no line is any good, and the answer is not steady)
      expect(model.w![0]).toBeCloseTo((expected.w as number[])[0], 2);
      expect(model.w![1]).toBeCloseTo((expected.w as number[])[1], 2);
      expect(model.b).toBeCloseTo(expected.b as number, 1);
    }
  });
});

describe('what the model is made of', () => {
  const BLOBS = CLASS_DATASETS.blobs.points;
  const model = fitSvm(BLOBS, 'linear', 1, 1)!;

  test('two groups that do not touch are separated perfectly, by a street with nothing in it', () => {
    expect(accuracy(BLOBS, model.predict)).toBe(1);
    for (const p of BLOBS) expect(Math.abs(model.decision(p))).toBeGreaterThanOrEqual(1 - 1e-3);
  });

  test('the support vectors are the points on the edge of the street: their decision value is +1 or -1', () => {
    expect(model.supportVectors.length).toBeGreaterThanOrEqual(2);
    expect(model.supportVectors.length).toBeLessThanOrEqual(4);
    for (const index of model.supportVectors) expect(Math.abs(model.decision(BLOBS[index]))).toBeCloseTo(1, 2);
  });

  test('the street is 2 ÷ (length of w) wide, and only the support vectors matter', () => {
    expect(model.margin!).toBeCloseTo(2 / Math.hypot(model.w![0], model.w![1]), 12);
    const onlySupport = fitSvm(model.supportVectors.map((index) => BLOBS[index]), 'linear', 1, 1)!;
    expect(onlySupport.w![0]).toBeCloseTo(model.w![0], 2);
    expect(onlySupport.w![1]).toBeCloseTo(model.w![1], 2);
  });

  test('a smaller C gives a wider street with more points inside it', () => {
    const OVERLAP = CLASS_DATASETS.overlap.points;
    const strict = fitSvm(OVERLAP, 'linear', 10, 1)!;
    const loose = fitSvm(OVERLAP, 'linear', 0.01, 1)!;
    expect(loose.margin!).toBeGreaterThan(strict.margin!);
    expect(loose.supportVectors.length).toBeGreaterThan(strict.supportVectors.length);
  });

  test('a ring needs a curved border: the linear kernel fails and the RBF kernel solves it', () => {
    const CIRCLES = CLASS_DATASETS.circles.points;
    expect(accuracy(CIRCLES, fitSvm(CIRCLES, 'linear', 1, 1)!.predict)).toBeLessThan(0.7);
    const rbf = fitSvm(CIRCLES, 'rbf', 1, 0.5)!;
    expect(accuracy(CIRCLES, rbf.predict)).toBe(1);
    expect(rbf.w).toBeNull();
    expect(rbf.margin).toBeNull();
  });
});

describe('edge cases', () => {
  test('fewer than two groups cannot be separated', () => {
    expect(fitSvm([{ x: 1, y: 1, label: 0 }, { x: 2, y: 2, label: 0 }], 'linear', 1, 1)).toBeNull();
    expect(fitSvm([], 'rbf', 1, 1)).toBeNull();
  });

  test('two points on top of each other with different groups: no crash, finite numbers', () => {
    const model = fitSvm([{ x: 3, y: 3, label: 0 }, { x: 3, y: 3, label: 1 }, { x: 1, y: 1, label: 0 }, { x: 6, y: 6, label: 1 }], 'linear', 1, 1)!;
    expect([model.b, ...model.alphas, model.decision({ x: 3, y: 3 })].every(Number.isFinite)).toBe(true);
  });

  test('settings at the ends of their ranges give finite numbers for both kernels', () => {
    const MOONS = CLASS_DATASETS.moons.points;
    for (const kernel of ['linear', 'rbf'] as Kernel[]) {
      for (const C of [0.01, 100]) {
        for (const gamma of [0.01, 10]) {
          const model = fitSvm(MOONS, kernel, C, gamma)!;
          expect([model.b, ...model.alphas, model.decision({ x: 5, y: 5 })].every(Number.isFinite), `${kernel} ${C} ${gamma}`).toBe(true);
          expect(model.alphas.every((alpha) => alpha >= 0 && alpha <= C + 1e-9)).toBe(true);
        }
      }
    }
  });

  test('odd settings are made safe: C and gamma must be positive numbers', () => {
    const MOONS = CLASS_DATASETS.moons.points;
    const model = fitSvm(MOONS, 'rbf', -1, NaN)!;
    expect(Number.isFinite(model.decision({ x: 5, y: 5 }))).toBe(true);
  });

  test('a group other than 1 counts as "not group 1" (so data with three groups still gives two sides)', () => {
    const three = CLASS_DATASETS.three.points;
    const model = fitSvm(three, 'linear', 1, 1)!;
    expect(new Set(three.map(model.predict))).toEqual(new Set([0, 1]));
  });
});

describe('inputs with big numbers', () => {
  test('support vectors are still found when the numbers are a thousand times bigger', () => {
    const big = CLASS_DATASETS.blobs.points.map((p) => ({ x: p.x * 1000, y: p.y * 1000, label: p.label }));
    const model = fitSvm(big, 'linear', 1, 1)!;
    expect(model.supportVectors.length).toBeGreaterThanOrEqual(2);
    expect(accuracy(big, model.predict)).toBe(1);
  });
});
