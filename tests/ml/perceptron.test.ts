import { describe, expect, test } from 'vitest';
import { CLASS_DATASETS, type Labelled } from '../../src/ml/classData';
import { MAX_EPOCHS, perceptronOutput, runPerceptron } from '../../src/ml/perceptron';

const accuracy = (points: Labelled[], w: [number, number], b: number) => points.filter((p) => perceptronOutput(w, b, p) === p.label).length / points.length;

describe('the perceptron rule, by hand', () => {
  // four points; group 1 lies up and to the right
  const points: Labelled[] = [
    { x: 2, y: 1, label: 1 },
    { x: -1, y: -1, label: 0 },
    { x: 1, y: 2, label: 1 },
    { x: -2, y: 1, label: 0 },
  ];
  const run = runPerceptron(points, { learningRate: 1, epochs: 10 });

  test('it starts with weights of 0, and a sum of exactly 0 counts as "group 1"', () => {
    expect(run.steps[0]).toMatchObject({ w: [0, 0], b: 0, point: -1, wasWrong: false });
    expect(perceptronOutput([0, 0], 0, { x: 5, y: 5 })).toBe(1);
    expect(perceptronOutput([1, 1], -3, { x: 1, y: 1 })).toBe(0);
  });

  test('a point that is right changes nothing; a point that is wrong moves the weights by (answer − output) × input', () => {
    // point 1 (2, 1), answer 1: sum 0 -> output 1 -> right
    expect(run.steps[1]).toMatchObject({ w: [0, 0], b: 0, point: 0, wasWrong: false });
    // point 2 (-1, -1), answer 0: sum 0 -> output 1 -> wrong: w = (0, 0) - (-1, -1) = (1, 1), b = 0 - 1 = -1
    expect(run.steps[2]).toMatchObject({ w: [1, 1], b: -1, point: 1, wasWrong: true });
    // point 3 (1, 2), answer 1: sum 1 + 2 - 1 = 2 -> output 1 -> right
    expect(run.steps[3]).toMatchObject({ w: [1, 1], b: -1, point: 2, wasWrong: false });
    // point 4 (-2, 1), answer 0: sum -2 + 1 - 1 = -2 -> output 0 -> right
    expect(run.steps[4]).toMatchObject({ w: [1, 1], b: -1, point: 3, wasWrong: false });
  });

  test('it stops after the first pass over the data without a mistake', () => {
    expect(run.mistakesPerEpoch).toEqual([1, 0]);
    expect(run.converged).toBe(true);
    expect(run.steps).toHaveLength(1 + 2 * 4);
    expect(run.steps.at(-1)!.epoch).toBe(2);
    expect(accuracy(points, run.steps.at(-1)!.w, run.steps.at(-1)!.b)).toBe(1);
  });

  test('the learning rate scales every step: with 0.5 the same points give half the weights', () => {
    const half = runPerceptron(points, { learningRate: 0.5, epochs: 10 });
    expect(half.steps[2]).toMatchObject({ w: [0.5, 0.5], b: -0.5 });
    expect(half.mistakesPerEpoch).toEqual([1, 0]);
  });
});

describe('on the datasets of the graphs', () => {
  test('two separate groups: it finds a line that separates them, and then makes no more mistakes', () => {
    const points = CLASS_DATASETS.blobs.points;
    const run = runPerceptron(points, { learningRate: 1, epochs: MAX_EPOCHS });
    expect(run.converged).toBe(true);
    expect(run.mistakesPerEpoch.at(-1)).toBe(0);
    expect(accuracy(points, run.steps.at(-1)!.w, run.steps.at(-1)!.b)).toBe(1);
  });

  test('the four corners (XOR): no line can separate them, so it never settles and stops at the limit', () => {
    const points = CLASS_DATASETS.xor.points;
    const run = runPerceptron(points, { learningRate: 1, epochs: MAX_EPOCHS });
    expect(run.converged).toBe(false);
    expect(run.mistakesPerEpoch).toHaveLength(MAX_EPOCHS);
    expect(Math.min(...run.mistakesPerEpoch)).toBeGreaterThan(5);
    expect(run.steps).toHaveLength(1 + MAX_EPOCHS * points.length);
  });

  test('two groups that overlap: it never settles either, but most points end on the right side', () => {
    const points = CLASS_DATASETS.overlap.points;
    const run = runPerceptron(points, { learningRate: 1, epochs: MAX_EPOCHS });
    expect(run.converged).toBe(false);
    const best = Math.min(...run.mistakesPerEpoch);
    expect(best).toBeLessThan(points.length * 0.3);
  });
});

describe('edge cases', () => {
  test('groups other than 1 count as group 0; one group only is learned at once', () => {
    const points: Labelled[] = [{ x: 1, y: 1, label: 2 }, { x: 2, y: 2, label: 2 }];
    const run = runPerceptron(points, { learningRate: 1, epochs: 5 });
    expect(run.converged).toBe(true);
    expect(run.steps.every((step) => Number.isFinite(step.b) && step.w.every(Number.isFinite))).toBe(true);
  });

  test('no points, no passes, or settings that are not numbers: only the starting step', () => {
    expect(runPerceptron([], { learningRate: 1, epochs: 5 }).steps).toHaveLength(1);
    expect(runPerceptron(CLASS_DATASETS.blobs.points, { learningRate: 1, epochs: 0 }).steps).toHaveLength(1);
    expect(runPerceptron(CLASS_DATASETS.blobs.points, { learningRate: 1, epochs: NaN }).steps).toHaveLength(1);
    const noRate = runPerceptron(CLASS_DATASETS.blobs.points, { learningRate: NaN, epochs: 2 });
    expect(noRate.steps.every((step) => step.w[0] === 0 && step.w[1] === 0 && step.b === 0)).toBe(true);
  });

  test('the number of passes is limited', () => {
    expect(runPerceptron(CLASS_DATASETS.xor.points, { learningRate: 1, epochs: 100000 }).mistakesPerEpoch).toHaveLength(MAX_EPOCHS);
  });

  test('two points at the same place with different groups cannot both be right: it does not loop for ever', () => {
    const points: Labelled[] = [{ x: 3, y: 3, label: 0 }, { x: 3, y: 3, label: 1 }];
    const run = runPerceptron(points, { learningRate: 1, epochs: MAX_EPOCHS });
    expect(run.converged).toBe(false);
    expect(run.mistakesPerEpoch).toHaveLength(MAX_EPOCHS);
  });
});
