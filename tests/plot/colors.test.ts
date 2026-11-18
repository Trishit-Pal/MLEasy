import { describe, expect, test } from 'vitest';
import { bandIndex, viridis } from '../../src/components/plot/colors';

describe('viridis colour scale', () => {
  test('runs from dark purple at 0 to yellow at 1', () => {
    expect(viridis(0)).toEqual([68, 1, 84]);
    expect(viridis(1)).toEqual([253, 231, 37]);
  });

  test('every channel is a whole number from 0 to 255', () => {
    for (let i = 0; i <= 100; i++) {
      for (const channel of viridis(i / 100)) {
        expect(Number.isInteger(channel)).toBe(true);
        expect(channel).toBeGreaterThanOrEqual(0);
        expect(channel).toBeLessThanOrEqual(255);
      }
    }
  });

  test('gets steadily brighter, so it also reads in grey', () => {
    const brightness = ([r, g, b]: number[]) => 0.2126 * r + 0.7152 * g + 0.0722 * b;
    let previous = -1;
    for (let i = 0; i <= 20; i++) {
      const now = brightness(viridis(i / 20));
      expect(now).toBeGreaterThan(previous);
      previous = now;
    }
  });

  test('values outside 0..1 and NaN are clamped', () => {
    expect(viridis(-3)).toEqual(viridis(0));
    expect(viridis(7)).toEqual(viridis(1));
    expect(viridis(NaN)).toEqual(viridis(0));
  });
});

describe('which colour band a value falls in', () => {
  test('linear: equal steps of value give equal steps of band', () => {
    expect(bandIndex(0, 0, 100, 10, 'linear')).toBe(0);
    expect(bandIndex(55, 0, 100, 10, 'linear')).toBe(5);
    expect(bandIndex(100, 0, 100, 10, 'linear')).toBe(9);
  });

  test('values below the minimum or above the maximum are clamped', () => {
    expect(bandIndex(-50, 0, 100, 10, 'linear')).toBe(0);
    expect(bandIndex(900, 0, 100, 10, 'linear')).toBe(9);
  });

  test('log: 1, 10, 100, 1000 are about evenly spaced', () => {
    const at = (value: number) => bandIndex(value, 1, 1000, 300, 'log');
    expect(at(1)).toBe(0);
    expect(at(1000)).toBe(299);
    expect(Math.abs(at(10) - 100)).toBeLessThanOrEqual(1);
    expect(Math.abs(at(100) - 200)).toBeLessThanOrEqual(1);
  });

  test('a flat surface (minimum equals maximum) and bad numbers give band 0', () => {
    expect(bandIndex(5, 5, 5, 10, 'linear')).toBe(0);
    expect(bandIndex(NaN, 0, 100, 10, 'linear')).toBe(0);
    expect(bandIndex(5, 5, 5, 10, 'log')).toBe(0);
  });
});
