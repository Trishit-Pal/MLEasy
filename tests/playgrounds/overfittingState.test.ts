import { describe, expect, test } from 'vitest';
import {
  ALL_POINTS,
  INITIAL,
  MAX_DEGREE,
  TEST_COUNT,
  X_DOMAIN,
  reduce,
  view,
  type Action,
  type State,
} from '../../src/playgrounds/overfittingState';

function after(...actions: Action[]): State {
  return actions.reduce(reduce, INITIAL);
}

describe('first view', () => {
  const v = view(INITIAL);

  test('splits the 40 points into training points and 10 test points with no overlap', () => {
    expect(ALL_POINTS).toHaveLength(40);
    expect(v.train).toHaveLength(INITIAL.trainCount);
    expect(v.test).toHaveLength(TEST_COUNT);
    const seen = new Set([...v.train, ...v.test].map((p) => `${p.x},${p.y}`));
    expect(seen.size).toBe(INITIAL.trainCount + TEST_COUNT);
  });

  test('draws the fitted curve across the whole graph with only finite values', () => {
    expect(v.curve.length).toBeGreaterThan(50);
    expect(v.curve[0].x).toBe(X_DOMAIN[0]);
    expect(v.curve[v.curve.length - 1].x).toBe(X_DOMAIN[1]);
    expect(v.curve.every((p) => Number.isFinite(p.y))).toBe(true);
  });

  test('gives the training loss and the test loss of the chosen degree', () => {
    expect(v.trainLoss).toBeGreaterThan(0);
    expect(v.testLoss).toBeGreaterThan(0);
    expect(v.usedDegree).toBe(INITIAL.degree);
    expect(v.message).toBeNull();
  });

  test('has a loss for every degree from 0 to the maximum, for the second graph', () => {
    expect(v.trainLosses).toHaveLength(MAX_DEGREE + 1);
    expect(v.testLosses).toHaveLength(MAX_DEGREE + 1);
    expect(v.trainLosses[3]).toEqual({ x: 3, y: view(after({ type: 'setDegree', degree: 3 })).trainLoss });
  });
});

describe('the three situations', () => {
  test('a straight line through curved data is "too simple"', () => {
    const v = view(after({ type: 'setDegree', degree: 1 }));
    expect(v.verdict).toBe('too-simple');
  });

  test('a very high degree is "too flexible": tiny training loss, big test loss', () => {
    const v = view(after({ type: 'setDegree', degree: 12 }));
    expect(v.verdict).toBe('too-flexible');
    expect(v.testLoss).toBeGreaterThan(3 * v.trainLoss);
  });

  test('the degree with the smallest test loss is "about right"', () => {
    const base = view(INITIAL);
    const v = view(after({ type: 'setDegree', degree: base.bestDegree }));
    expect(v.verdict).toBe('about-right');
    expect(base.bestDegree).toBeGreaterThanOrEqual(2);
    expect(base.bestDegree).toBeLessThanOrEqual(7);
  });

  test('the training loss never goes up when the degree goes up', () => {
    const { trainLosses } = view(INITIAL);
    for (let d = 1; d < trainLosses.length; d++) expect(trainLosses[d].y).toBeLessThanOrEqual(trainLosses[d - 1].y + 1e-6);
  });
});

describe('controls', () => {
  test('the degree stays between 0 and the maximum', () => {
    expect(after({ type: 'setDegree', degree: -2 }).degree).toBe(0);
    expect(after({ type: 'setDegree', degree: 99 }).degree).toBe(MAX_DEGREE);
  });

  test('"new split" changes which points are for training', () => {
    expect(view(after({ type: 'newSplit' })).train).not.toEqual(view(INITIAL).train);
  });

  test('more training points make a flexible model less wild on the test points', () => {
    const few = view(after({ type: 'setDegree', degree: 9 }, { type: 'setTrainCount', trainCount: 10 }));
    const many = view(after({ type: 'setDegree', degree: 9 }, { type: 'setTrainCount', trainCount: 30 }));
    expect(many.testLoss).toBeLessThan(few.testLoss);
  });

  test('the number of training points stays between 4 and 30', () => {
    expect(after({ type: 'setTrainCount', trainCount: 1 }).trainCount).toBe(4);
    expect(after({ type: 'setTrainCount', trainCount: 99 }).trainCount).toBe(30);
  });

  test('reset brings back the first state', () => {
    expect(reduce(after({ type: 'setDegree', degree: 9 }, { type: 'newSplit' }), { type: 'reset' })).toEqual(INITIAL);
  });
});

describe('a degree that is too high for the number of points (Review Focus 3)', () => {
  const v = view(after({ type: 'setTrainCount', trainCount: 5 }, { type: 'setDegree', degree: 12 }));

  test('the degree is cut down to (points - 1) and the page says so', () => {
    expect(v.usedDegree).toBe(4);
    expect(v.message).toEqual({
      tone: 'info',
      text: 'With 5 training points the degree cannot be higher than 4, so degree 4 is used.',
    });
  });

  test('the curve passes through every training point and nothing is NaN or infinite', () => {
    expect(v.trainLoss).toBeLessThan(1e-6);
    expect(v.curve.every((p) => Number.isFinite(p.y))).toBe(true);
    expect(Number.isFinite(v.testLoss)).toBe(true);
    expect([...v.trainLosses, ...v.testLosses].every((p) => Number.isFinite(p.y))).toBe(true);
  });
});

describe('the verdict never contradicts the numbers beside it', () => {
  const with30 = (degree: number) => view(after({ type: 'setTrainCount', trainCount: 30 }, { type: 'setDegree', degree }));

  test('with 30 training points a degree 9 curve is no longer called "too flexible": its test loss is close to the best', () => {
    const v = with30(9);
    expect(v.testLoss).toBeLessThan(12);
    expect(v.verdict).toBe('about-right');
  });

  test('a small difference from a lucky best degree is not called "too simple"', () => {
    expect(with30(3).verdict).toBe('about-right');
  });

  test('a degree is only called worse when it is clearly worse in both ways: 1.5 times the best loss and at least 8 above it', () => {
    for (let trainCount = 4; trainCount <= 30; trainCount += 2) {
      for (let degree = 0; degree <= 12; degree++) {
        const v = view(after({ type: 'setTrainCount', trainCount }, { type: 'setDegree', degree }));
        const best = v.testLosses[v.bestDegree].y;
        const isClearlyWorse = v.testLoss > 1.5 * best && v.testLoss - best > 8;
        expect(v.verdict !== 'about-right', `${trainCount} points, degree ${degree}`).toBe(isClearlyWorse);
      }
    }
  });
});
