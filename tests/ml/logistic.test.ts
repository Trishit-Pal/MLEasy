import { describe, expect, test } from 'vitest';
import passFail from '../../src/data/datasets/pass-fail.json';
import { CLASS_DATASETS, type Labelled } from '../../src/ml/classData';
import { fitLogistic, logLoss, probability, runLogistic, sigmoid } from '../../src/ml/logistic';
import fixture from '../fixtures/classification.json';

const OVERLAP = CLASS_DATASETS.overlap.points;
const BLOBS = CLASS_DATASETS.blobs.points; // two groups that a straight line separates perfectly
const HOURS: Labelled[] = passFail.map((p) => ({ x: p.x, y: 0, label: p.label }));

describe('sigmoid: squeezes any number into 0..1', () => {
  test('is one half at 0, close to 1 for big numbers and close to 0 for very negative ones', () => {
    expect(sigmoid(0)).toBe(0.5);
    expect(sigmoid(2)).toBeCloseTo(0.8808, 4);
    expect(sigmoid(-2)).toBeCloseTo(0.1192, 4);
  });

  test('never overflows: huge inputs give exactly 1 or 0, not NaN', () => {
    expect(sigmoid(1000)).toBe(1);
    expect(sigmoid(-1000)).toBe(0);
    expect(sigmoid(Infinity)).toBe(1);
    expect(sigmoid(-Infinity)).toBe(0);
  });
});

describe('log loss', () => {
  const model = { w: [1, 0] as [number, number], b: 0 };

  test('a worked example: two points, chances 0.8808 and 0.1192 of class 1', () => {
    const points = [{ x: 2, y: 0, label: 1 }, { x: -2, y: 0, label: 0 }];
    expect(logLoss(points, model)).toBeCloseTo(-Math.log(0.8808), 4); // both are right with a chance of 0.8808
  });

  test('a confident wrong answer costs a lot, but never infinitely much', () => {
    const loss = logLoss([{ x: 1000, y: 0, label: 0 }], model);
    expect(loss).toBeGreaterThan(20);
    expect(Number.isFinite(loss)).toBe(true);
  });

  test('no points give a loss of 0', () => {
    expect(logLoss([], model)).toBe(0);
  });
});

describe('the best logistic model agrees with scikit-learn', () => {
  test('two inputs, on the overlapping groups', () => {
    const model = fitLogistic(OVERLAP)!;
    const expected = fixture.logistic.overlap;
    expect(model.w[0]).toBeCloseTo(expected.w[0], 3);
    expect(model.w[1]).toBeCloseTo(expected.w[1], 3);
    expect(model.b).toBeCloseTo(expected.b, 2);
    expect(logLoss(OVERLAP, model)).toBeCloseTo(expected.loss, 6);
    expect(probability(model, { x: 5, y: 5 })).toBeCloseTo(expected.at_5_5, 4);
  });

  test('one input (hours studied): the second weight stays 0', () => {
    const model = fitLogistic(HOURS)!;
    const expected = fixture.logistic.passFail;
    expect(model.w[0]).toBeCloseTo(expected.w, 3);
    expect(model.w[1]).toBe(0);
    expect(model.b).toBeCloseTo(expected.b, 2);
    expect(probability(model, { x: 6, y: 0 })).toBeCloseTo(expected.at_6, 4);
  });

  test('there is no best model when a line separates the groups perfectly, or when there is only one group', () => {
    expect(fitLogistic(BLOBS)).toBeNull();
    expect(fitLogistic(OVERLAP.filter((p) => p.label === 1))).toBeNull();
    expect(fitLogistic([])).toBeNull();
  });
});

describe('training by gradient descent', () => {
  test('starts with all weights at 0: every point has a chance of one half, so the loss is ln 2', () => {
    const run = runLogistic(OVERLAP, 1, 10)!;
    expect(run.history[0]).toEqual({ w: [0, 0], b: 0 });
    expect(run.losses[0]).toBeCloseTo(Math.log(2), 12);
    expect(run.history).toHaveLength(11);
    expect(run.losses).toHaveLength(11);
  });

  test('with a sensible learning rate the loss falls at every step', () => {
    const run = runLogistic(OVERLAP, 1, 200)!;
    for (let i = 1; i < run.losses.length; i++) expect(run.losses[i]).toBeLessThanOrEqual(run.losses[i - 1] + 1e-12);
  });

  test('a long run arrives at the best model', () => {
    const run = runLogistic(OVERLAP, 5, 500)!;
    const best = fitLogistic(OVERLAP)!;
    expect(run.losses[500]).toBeLessThan(logLoss(OVERLAP, best) + 2e-3);
    expect(run.separable).toBe(false);
    // the boundary of the trained model is close to the best one: both give nearly the same chance at the middle of the graph
    expect(probability(run.history[500], { x: 5, y: 5 })).toBeCloseTo(probability(best, { x: 5, y: 5 }), 1);
  });

  test('groups that a line separates perfectly: the weights keep growing, every number stays finite, and the run says so', () => {
    const run = runLogistic(BLOBS, 10, 500)!;
    expect(run.separable).toBe(true);
    const size = (step: number) => Math.hypot(...run.history[step].w);
    expect(size(500)).toBeGreaterThan(size(250));
    expect(size(250)).toBeGreaterThan(size(100));
    for (const model of run.history) expect([...model.w, model.b].every(Number.isFinite)).toBe(true);
    expect(run.losses.every(Number.isFinite)).toBe(true);
  });

  test('one group only, or no points, cannot be trained', () => {
    expect(runLogistic(OVERLAP.filter((p) => p.label === 0), 1, 10)).toBeNull();
    expect(runLogistic([], 1, 10)).toBeNull();
  });

  test('points that all share one x value still train (that input is simply not used)', () => {
    const column = [{ x: 3, y: 1, label: 0 }, { x: 3, y: 2, label: 0 }, { x: 3, y: 6, label: 1 }, { x: 3, y: 7, label: 1 }, { x: 3, y: 4, label: 1 }, { x: 3, y: 4.5, label: 0 }];
    const run = runLogistic(column, 1, 50)!;
    expect(run.history[50].w[0]).toBe(0);
    expect(run.history[50].w[1]).toBeGreaterThan(0);
    expect(run.losses.every(Number.isFinite)).toBe(true);
  });

  test('odd settings are made safe: a negative learning rate counts as 0 and the steps are a whole number of at least 0', () => {
    const still = runLogistic(OVERLAP, -3, 5)!;
    expect(still.history[5]).toEqual({ w: [0, 0], b: 0 });
    expect(runLogistic(OVERLAP, 1, 2.7)!.history).toHaveLength(4);
    expect(runLogistic(OVERLAP, 1, -5)!.history).toHaveLength(1);
  });
});
