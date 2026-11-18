import { describe, expect, test } from 'vitest';
import { CLASS_DATASETS } from '../../src/ml/classData';
import { probability, runLogistic } from '../../src/ml/logistic';
import { classChances, crossEntropy, predictClass, runSoftmax, softmax } from '../../src/ml/softmax';
import fixture from '../fixtures/classification.json';

const THREE = CLASS_DATASETS.three.points;
const OVERLAP = CLASS_DATASETS.overlap.points;
const sum = (values: number[]) => values.reduce((total, v) => total + v, 0);

describe('softmax: turns one score per class into chances that add up to 1', () => {
  test('the worked example of the lesson: scores 2, 1 and 0', () => {
    const chances = softmax([2, 1, 0]);
    expect(chances[0]).toBeCloseTo(0.665, 3);
    expect(chances[1]).toBeCloseTo(0.245, 3);
    expect(chances[2]).toBeCloseTo(0.09, 3);
    expect(sum(chances)).toBeCloseTo(1, 12);
  });

  test('equal scores give equal shares, and the biggest score gets the biggest share', () => {
    expect(softmax([3, 3, 3, 3])).toEqual([0.25, 0.25, 0.25, 0.25]);
    const chances = softmax([1, 5, 2]);
    expect(chances[1]).toBeGreaterThan(chances[2]);
    expect(chances[2]).toBeGreaterThan(chances[0]);
  });

  test('adding the same number to every score changes nothing', () => {
    const a = softmax([2, 1, 0]);
    const b = softmax([102, 101, 100]);
    a.forEach((value, i) => expect(b[i]).toBeCloseTo(value, 12));
  });

  test('huge scores do not overflow: the result is still made of finite chances that add up to 1', () => {
    const chances = softmax([1000, 999, -1000]);
    expect(chances.every(Number.isFinite)).toBe(true);
    expect(sum(chances)).toBeCloseTo(1, 12);
    expect(chances[0]).toBeCloseTo(0.731, 3);
    expect(softmax([])).toEqual([]);
  });
});

describe('training on three groups', () => {
  test('starts with all weights at 0: every class gets one third, and the loss is ln 3', () => {
    const run = runSoftmax(THREE, 3, 1, 10)!;
    expect(run.history).toHaveLength(11);
    expect(classChances(run.history[0], { x: 4, y: 7 })).toEqual([1 / 3, 1 / 3, 1 / 3]);
    expect(run.losses[0]).toBeCloseTo(Math.log(3), 12);
  });

  test('with a sensible learning rate the loss falls at every step', () => {
    const run = runSoftmax(THREE, 3, 1, 200)!;
    for (let i = 1; i < run.losses.length; i++) expect(run.losses[i]).toBeLessThanOrEqual(run.losses[i - 1] + 1e-12);
  });

  test('a long run arrives at the model scikit-learn finds: the same loss and the same chances', () => {
    const run = runSoftmax(THREE, 3, 5, 3000)!;
    const model = run.history[3000];
    expect(run.losses[3000]).toBeLessThan(fixture.softmax.loss + 1e-3);
    expect(crossEntropy(THREE, model)).toBeCloseTo(run.losses[3000], 12);
    fixture.softmax.probes.forEach(([x, y], i) => {
      const chances = classChances(model, { x, y });
      chances.forEach((value, k) => expect(Math.abs(value - fixture.softmax.chances[i][k])).toBeLessThan(0.03));
    });
    const right = THREE.filter((p) => predictClass(model, p) === p.label).length / THREE.length;
    expect(right).toBeCloseTo(fixture.softmax.accuracy, 6);
  });

  test('the chances of a point always add up to 1, at every step', () => {
    const run = runSoftmax(THREE, 3, 2, 50)!;
    for (const model of run.history) expect(sum(classChances(model, { x: 5, y: 5 }))).toBeCloseTo(1, 12);
  });
});

describe('special cases', () => {
  test('with two classes it is logistic regression (softmax moves twice as fast for the same learning rate)', () => {
    const two = runSoftmax(OVERLAP, 2, 1, 60)!;
    const logistic = runLogistic(OVERLAP, 2, 60)!;
    for (const p of [{ x: 5, y: 5 }, { x: 2, y: 7 }, { x: 8, y: 3 }]) {
      expect(classChances(two.history[60], p)[1]).toBeCloseTo(probability(logistic.history[60], p), 9);
    }
  });

  test('a class without any examples ends with a very small chance everywhere, and nothing breaks', () => {
    const run = runSoftmax(OVERLAP, 4, 2, 300)!; // labels 0 and 1 only, but four classes are asked for
    const chances = classChances(run.history[300], { x: 5, y: 5 });
    expect(chances).toHaveLength(4);
    expect(chances[2]).toBeLessThan(0.02);
    expect(chances[3]).toBeLessThan(0.02);
    expect(run.losses.every(Number.isFinite)).toBe(true);
  });

  test('fewer than two different classes cannot be trained', () => {
    expect(runSoftmax(OVERLAP.filter((p) => p.label === 0), 3, 1, 10)).toBeNull();
    expect(runSoftmax([], 3, 1, 10)).toBeNull();
  });

  test('a tie between two classes goes to the lower class number', () => {
    const model = { W: [[0, 0], [0, 0], [0, 0]] as [number, number][], b: [1, 1, 0] };
    expect(predictClass(model, { x: 3, y: 3 })).toBe(0);
  });

  test('a confident wrong answer costs a lot, but never infinitely much', () => {
    const model = { W: [[100, 0], [-100, 0]] as [number, number][], b: [0, 0] };
    const loss = crossEntropy([{ x: 10, y: 0, label: 1 }], model);
    expect(loss).toBeGreaterThan(20);
    expect(Number.isFinite(loss)).toBe(true);
  });

  test('odd settings are made safe', () => {
    expect(runSoftmax(THREE, 3, -1, 5)!.losses[5]).toBeCloseTo(Math.log(3), 12); // a negative learning rate counts as 0
    expect(runSoftmax(THREE, 3, 1, 2.6)!.history).toHaveLength(4);
    expect(runSoftmax(THREE, 3, 1, NaN)!.history).toHaveLength(1);
  });
});
