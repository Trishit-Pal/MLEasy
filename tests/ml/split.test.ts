import { describe, expect, test } from 'vitest';
import { HOURS_SCORE } from '../../src/ml/datasets';
import { kFolds, trainTestSplit } from '../../src/ml/split';

describe('train/test split', () => {
  test('every point lands in exactly one of the two groups', () => {
    const { trainIndex, testIndex } = trainTestSplit(HOURS_SCORE, 0.3, 1);
    expect([...trainIndex, ...testIndex].sort((a, b) => a - b)).toEqual(HOURS_SCORE.map((_, i) => i));
  });

  test('the test group has the asked share of the points', () => {
    const { train, test: held } = trainTestSplit(HOURS_SCORE, 0.3, 1);
    expect(held).toHaveLength(9);
    expect(train).toHaveLength(21);
  });

  test('the same seed gives the same split, a different seed a different one', () => {
    expect(trainTestSplit(HOURS_SCORE, 0.3, 4).testIndex).toEqual(trainTestSplit(HOURS_SCORE, 0.3, 4).testIndex);
    expect(trainTestSplit(HOURS_SCORE, 0.3, 4).testIndex).not.toEqual(trainTestSplit(HOURS_SCORE, 0.3, 5).testIndex);
  });

  test('neither group is ever empty, whatever the share (Review Focus 4)', () => {
    for (const share of [0, 0.001, 0.5, 0.999, 1, -3, 7, NaN]) {
      const { train, test: held } = trainTestSplit(HOURS_SCORE, share, 1);
      expect(train.length).toBeGreaterThanOrEqual(1);
      expect(held.length).toBeGreaterThanOrEqual(1);
      expect(train.length + held.length).toBe(HOURS_SCORE.length);
    }
  });

  test('two points give one for training and one for testing', () => {
    const { train, test: held } = trainTestSplit([{ x: 1, y: 1 }, { x: 2, y: 2 }], 0.9, 1);
    expect(train).toHaveLength(1);
    expect(held).toHaveLength(1);
  });

  test('fewer than two points cannot be split: all go to training', () => {
    expect(trainTestSplit([{ x: 1, y: 1 }], 0.5, 1)).toMatchObject({ train: [{ x: 1, y: 1 }], test: [] });
    expect(trainTestSplit([], 0.5, 1)).toMatchObject({ train: [], test: [] });
  });
});

describe('k folds', () => {
  test('every index is in exactly one fold', () => {
    const folds = kFolds(30, 5, 1);
    expect(folds).toHaveLength(5);
    expect(folds.flat().sort((a, b) => a - b)).toEqual(Array.from({ length: 30 }, (_, i) => i));
  });

  test('fold sizes differ by at most one', () => {
    const sizes = kFolds(32, 5, 1).map((fold) => fold.length);
    expect(Math.max(...sizes) - Math.min(...sizes)).toBeLessThanOrEqual(1);
    expect(sizes.reduce((a, b) => a + b, 0)).toBe(32);
  });

  test('the folds are shuffled, and the seed decides how', () => {
    expect(kFolds(30, 5, 1)).toEqual(kFolds(30, 5, 1));
    expect(kFolds(30, 5, 1)).not.toEqual(kFolds(30, 5, 2));
    expect(kFolds(30, 5, 1)[0]).not.toEqual([0, 1, 2, 3, 4, 5]);
  });

  test('k is kept between 2 and the number of points, so no fold is empty', () => {
    expect(kFolds(4, 10, 1)).toHaveLength(4);
    expect(kFolds(30, 1, 1)).toHaveLength(2);
    expect(kFolds(30, 0, 1)).toHaveLength(2);
    expect(kFolds(4, 10, 1).every((fold) => fold.length === 1)).toBe(true);
  });

  test('fewer than two points give no folds', () => {
    expect(kFolds(1, 5, 1)).toEqual([]);
    expect(kFolds(0, 5, 1)).toEqual([]);
  });
});
