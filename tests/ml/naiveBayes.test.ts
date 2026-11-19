import { describe, expect, test } from 'vitest';
import { CLASS_DATASETS, type Labelled } from '../../src/ml/classData';
import { fitGaussianNB } from '../../src/ml/naiveBayes';
import fixture from '../fixtures/classification.json';

const sum = (values: number[]) => values.reduce((total, v) => total + v, 0);

describe('Gaussian naive Bayes agrees with scikit-learn', () => {
  for (const dataset of ['overlap', 'three'] as const) {
    const model = fitGaussianNB(CLASS_DATASETS[dataset].points)!;
    const expected = fixture.bayes[dataset];

    test(`${dataset}: the share, the centre and the spread of every group`, () => {
      model.priors.forEach((prior, k) => expect(prior).toBeCloseTo(expected.priors[k], 12));
      model.means.forEach((mean, k) => {
        expect(mean.x).toBeCloseTo(expected.means[k][0], 9);
        expect(mean.y).toBeCloseTo(expected.means[k][1], 9);
      });
      model.variances.forEach((variance, k) => {
        expect(variance.x).toBeCloseTo(expected.variances[k][0], 9);
        expect(variance.y).toBeCloseTo(expected.variances[k][1], 9);
      });
    });

    test(`${dataset}: the chances at eight points, also far away from all the data`, () => {
      fixture.bayes.probes.forEach(([x, y], i) => {
        const chances = model.chances({ x, y });
        chances.forEach((value, k) => expect(value).toBeCloseTo(expected.chances[i][k], 9));
        expect(sum(chances)).toBeCloseTo(1, 12);
      });
    });

    test(`${dataset}: the same share of right answers`, () => {
      const points = CLASS_DATASETS[dataset].points;
      expect(points.filter((p) => model.predict(p) === p.label).length / points.length).toBeCloseTo(expected.accuracy, 12);
    });
  }
});

describe('what the model learns, on a tiny example', () => {
  const points: Labelled[] = [
    { x: 1, y: 2, label: 0 },
    { x: 3, y: 4, label: 0 },
    { x: 7, y: 8, label: 1 },
    { x: 9, y: 8, label: 1 },
    { x: 8, y: 5, label: 1 },
    { x: 8, y: 7, label: 1 },
  ];
  const model = fitGaussianNB(points)!;

  test('the prior of a group is its share of the points', () => {
    expect(model.priors[0]).toBeCloseTo(2 / 6, 12);
    expect(model.priors[1]).toBeCloseTo(4 / 6, 12);
  });

  test('the centre is the average of the group, and the variance the average squared distance from it', () => {
    expect(model.means[0]).toEqual({ x: 2, y: 3 });
    expect(model.variances[0].x).toBeCloseTo(1, 6);
    expect(model.means[1]).toEqual({ x: 8, y: 7 });
    expect(model.variances[1].x).toBeCloseTo(0.5, 6);
    expect(model.variances[1].y).toBeCloseTo(1.5, 6);
  });

  test('the parts of the calculation multiply to the chances: prior × fit of the first input × fit of the second', () => {
    const p = { x: 4, y: 5 };
    const parts = model.parts(p);
    const products = parts.map((part) => part.prior * part.fitX * part.fitY);
    const chances = model.chances(p);
    chances.forEach((value, k) => expect(value).toBeCloseTo(products[k] / sum(products), 9));
    expect(model.predict(p)).toBe(chances[0] > chances[1] ? 0 : 1);
  });
});

describe('edge cases never divide by 0', () => {
  test('a group with a single point gets a tiny spread instead of none', () => {
    const model = fitGaussianNB([{ x: 1, y: 1, label: 0 }, { x: 5, y: 5, label: 1 }, { x: 6, y: 7, label: 1 }, { x: 7, y: 5, label: 1 }])!;
    expect(model.variances[0].x).toBeGreaterThan(0);
    const chances = model.chances({ x: 3, y: 3 });
    expect(chances.every(Number.isFinite)).toBe(true);
    expect(sum(chances)).toBeCloseTo(1, 12);
    expect(model.predict({ x: 1, y: 1 })).toBe(0);
  });

  test('a group whose points all share one x value still gives finite chances', () => {
    const model = fitGaussianNB([{ x: 2, y: 1 }, { x: 2, y: 3 }, { x: 2, y: 5 }].map((p) => ({ ...p, label: 0 })).concat([{ x: 6, y: 2, label: 1 }, { x: 8, y: 4, label: 1 }]))!;
    for (const p of [{ x: 2, y: 3 }, { x: 2.5, y: 3 }, { x: 7, y: 3 }, { x: 100, y: -100 }]) {
      const chances = model.chances(p);
      expect(chances.every(Number.isFinite), JSON.stringify(p)).toBe(true);
      expect(sum(chances)).toBeCloseTo(1, 12);
    }
  });

  test('every point at the same place: no spread at all, and still no NaN', () => {
    const model = fitGaussianNB([{ x: 3, y: 3, label: 0 }, { x: 3, y: 3, label: 0 }, { x: 3, y: 3, label: 1 }])!;
    const chances = model.chances({ x: 3, y: 3 });
    expect(chances.every(Number.isFinite)).toBe(true);
    expect(chances[0]).toBeCloseTo(2 / 3, 9); // nothing but the priors can tell the groups apart
  });

  test('a group number without any points is skipped: its chance is 0 everywhere', () => {
    const model = fitGaussianNB([{ x: 1, y: 1, label: 0 }, { x: 2, y: 2, label: 0 }, { x: 8, y: 8, label: 2 }, { x: 9, y: 7, label: 2 }])!;
    const chances = model.chances({ x: 5, y: 5 });
    expect(chances).toHaveLength(3);
    expect(chances[1]).toBe(0);
    expect(sum(chances)).toBeCloseTo(1, 12);
  });

  test('fewer than two groups cannot be learned', () => {
    expect(fitGaussianNB([{ x: 1, y: 1, label: 0 }, { x: 2, y: 2, label: 0 }])).toBeNull();
    expect(fitGaussianNB([])).toBeNull();
  });
});
