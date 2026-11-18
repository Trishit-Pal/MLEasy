import { describe, expect, test } from 'vitest';
import fixture from '../fixtures/probability.json';
import { histogram, normalCdf, normalPdf, probabilityBetween, sampleNormal, simulate, standardDeviation, average } from '../../src/ml/probability';
import {
  BELL_INITIAL,
  CHANCE_INITIAL,
  bellView,
  chanceView,
  reduceBell,
  reduceChance,
  type BellAction,
  type BellState,
  type ChanceAction,
  type ChanceState,
} from '../../src/playgrounds/probabilityState';

const chanceAfter = (...actions: ChanceAction[]): ChanceState => actions.reduce(reduceChance, CHANCE_INITIAL);
const bellAfter = (...actions: BellAction[]): BellState => actions.reduce(reduceBell, BELL_INITIAL);

describe('the bell curve agrees with SciPy', () => {
  test.each(fixture.points)('height and area to the left at x = $x (mean $mean, spread $sd)', ({ x, mean, sd, pdf, cdf }) => {
    expect(normalPdf(x, mean, sd)).toBeCloseTo(pdf, 10);
    expect(normalCdf(x, mean, sd)).toBeCloseTo(cdf, 6);
  });

  test.each(fixture.between)('chance of a value between $a and $b (mean $mean, spread $sd)', ({ a, b, mean, sd, probability }) => {
    expect(probabilityBetween(a, b, mean, sd)).toBeCloseTo(probability, 6);
  });

  test('the bounds may be given in either order', () => {
    expect(probabilityBetween(1, -1, 0, 1)).toBeCloseTo(probabilityBetween(-1, 1, 0, 1), 12);
  });

  test('the whole curve has an area of 1 and no part has a negative chance', () => {
    expect(probabilityBetween(-50, 50, 0, 1)).toBeCloseTo(1, 6);
    expect(probabilityBetween(2, 2, 0, 1)).toBe(0);
    expect(probabilityBetween(40, 50, 0, 1)).toBeGreaterThanOrEqual(0);
  });
});

describe('simulation', () => {
  test('a coin gives only 0 (tails) and 1 (heads); a die gives 1 to 6', () => {
    expect(new Set(simulate('coin', 500, 1))).toEqual(new Set([0, 1]));
    expect(new Set(simulate('die', 2000, 1))).toEqual(new Set([1, 2, 3, 4, 5, 6]));
  });

  test('the same seed gives the same throws, a different seed different ones', () => {
    expect(simulate('die', 50, 3)).toEqual(simulate('die', 50, 3));
    expect(simulate('die', 50, 3)).not.toEqual(simulate('die', 50, 4));
  });

  test('with many throws the share of heads is close to one half', () => {
    const throws = simulate('coin', 20000, 7);
    expect(Math.abs(average(throws)! - 0.5)).toBeLessThan(0.02);
  });

  test('samples from a bell curve have about the asked mean and spread', () => {
    const values = sampleNormal(20000, 165, 7, 5);
    expect(Math.abs(average(values)! - 165)).toBeLessThan(0.3);
    expect(Math.abs(standardDeviation(values)! - 7)).toBeLessThan(0.3);
  });
});

describe('average and spread', () => {
  test('of 2, 4, 4, 4, 5, 5, 7, 9: average 5 and spread 2', () => {
    const values = [2, 4, 4, 4, 5, 5, 7, 9];
    expect(average(values)).toBe(5);
    expect(standardDeviation(values)).toBe(2);
  });

  test('no values give no average and no spread, not NaN', () => {
    expect(average([])).toBeNull();
    expect(standardDeviation([])).toBeNull();
  });
});

describe('histogram', () => {
  test('counts how many values fall into each bin, as a share per unit of width', () => {
    const bars = histogram([0.1, 0.2, 0.7, 1.4], 0.5, [0, 1.5]);
    expect(bars.map((b) => b.count)).toEqual([2, 1, 1]);
    expect(bars.map((b) => b.x)).toEqual([0.25, 0.75, 1.25]); // middle of each bin
    const totalArea = bars.reduce((sum, b) => sum + b.density * 0.5, 0);
    expect(totalArea).toBeCloseTo(1, 12);
  });

  test('values outside the range are left out, and no values give flat bars', () => {
    expect(histogram([5, -5, 0.3], 0.5, [0, 1]).map((b) => b.count)).toEqual([1, 0]);
    expect(histogram([], 0.5, [0, 1]).every((b) => b.density === 0)).toBe(true);
  });
});

describe('the coin and die playground', () => {
  test('starts with 100 coin throws and shows the share of heads after every throw', () => {
    const v = chanceView(CHANCE_INITIAL);
    expect(v.running).toHaveLength(100);
    expect(v.running[0].x).toBe(1);
    expect(v.running[99].y).toBe(v.shareNow);
    expect(v.truth).toBe(0.5);
    expect(v.hits + v.counts[0].count).toBe(100); // heads + tails
  });

  test('for a die it watches the share of sixes, whose true chance is one sixth', () => {
    const v = chanceView(chanceAfter({ type: 'setKind', kind: 'die' }));
    expect(v.truth).toBeCloseTo(1 / 6, 12);
    expect(v.counts).toHaveLength(6);
    expect(v.counts.reduce((sum, c) => sum + c.count, 0)).toBe(100);
    expect(v.hits).toBe(v.counts[5].count);
  });

  test('more throws bring the share closer to the true chance', () => {
    const few = chanceView(chanceAfter({ type: 'setThrows', throws: 10 }));
    const many = chanceView(chanceAfter({ type: 'setThrows', throws: 2000 }));
    expect(Math.abs(many.shareNow - 0.5)).toBeLessThan(0.05);
    expect(many.running).toHaveLength(2000);
    expect(few.running).toHaveLength(10);
  });

  test('"throw again" gives new throws', () => {
    expect(chanceView(chanceAfter({ type: 'again' })).running).not.toEqual(chanceView(CHANCE_INITIAL).running);
  });

  test('the number of throws stays between 1 and 2000', () => {
    expect(chanceAfter({ type: 'setThrows', throws: 0 }).throws).toBe(1);
    expect(chanceAfter({ type: 'setThrows', throws: 99999 }).throws).toBe(2000);
    expect(chanceView(chanceAfter({ type: 'setThrows', throws: 0 })).running).toHaveLength(1);
  });
});

describe('the bell curve playground', () => {
  test('starts with mean 0, spread 1 and the area from -1 to 1, which is about 68%', () => {
    const v = bellView(BELL_INITIAL);
    expect(v.probability).toBeCloseTo(0.6827, 4);
    expect(v.curve.every((p) => Number.isFinite(p.y) && p.y >= 0)).toBe(true);
    expect(v.area.length).toBeGreaterThan(10);
    expect(v.area.every((bar) => bar.x >= -1 && bar.x <= 1)).toBe(true);
  });

  test('a wider spread makes the curve lower and wider', () => {
    const narrow = bellView(BELL_INITIAL);
    const wide = bellView(bellAfter({ type: 'setSd', sd: 2 }));
    const peak = (v: typeof narrow) => Math.max(...v.curve.map((p) => p.y));
    expect(peak(wide)).toBeLessThan(peak(narrow));
    expect(wide.probability).toBeLessThan(narrow.probability); // less of the curve lies between -1 and 1
  });

  test('moving the mean slides the curve without changing its height', () => {
    const moved = bellView(bellAfter({ type: 'setMean', mean: 2 }));
    const peakAt = moved.curve.reduce((best, p) => (p.y > best.y ? p : best));
    expect(peakAt.x).toBeCloseTo(2, 1);
    expect(peakAt.y).toBeCloseTo(Math.max(...bellView(BELL_INITIAL).curve.map((p) => p.y)), 3);
  });

  test('the two bounds can cross: the area is still between the smaller and the larger', () => {
    const crossed = bellView(bellAfter({ type: 'setA', a: 1.5 }, { type: 'setB', b: -0.5 }));
    expect(crossed.low).toBe(-0.5);
    expect(crossed.high).toBe(1.5);
    expect(crossed.probability).toBeCloseTo(probabilityBetween(-0.5, 1.5, 0, 1), 12);
  });

  test('the spread can never be zero or negative', () => {
    expect(bellAfter({ type: 'setSd', sd: 0 }).sd).toBeGreaterThan(0);
    expect(bellAfter({ type: 'setSd', sd: -4 }).sd).toBeGreaterThan(0);
    expect(Number.isFinite(bellView(bellAfter({ type: 'setSd', sd: 0 })).probability)).toBe(true);
  });

  test('drawing samples adds a histogram, and the share of samples in the area is near the probability', () => {
    expect(bellView(BELL_INITIAL).histogram).toEqual([]);
    const v = bellView(bellAfter({ type: 'setSamples', samples: 2000 }));
    expect(v.histogram.length).toBeGreaterThan(10);
    expect(v.histogram.every((bar) => bar.height > 0)).toBe(true); // empty bins are not drawn
    expect(v.sampleShare).not.toBeNull();
    expect(Math.abs(v.sampleShare! - v.probability)).toBeLessThan(0.05);
  });

  test('reset brings back the first state', () => {
    expect(reduceBell(bellAfter({ type: 'setMean', mean: 1 }, { type: 'setSamples', samples: 500 }), { type: 'reset' })).toEqual(BELL_INITIAL);
  });
});

describe('the "spreads" buttons of the bell curve', () => {
  test.each([
    [0, 3],
    [3, 3],
    [-3, 2],
    [3, 0.3],
  ])('mean %f, spread %f: 2 spreads cover 0.954 and 3 spreads 0.997, not less because of the edge of the graph', (mean, sd) => {
    const around = (count: number) =>
      bellView(bellAfter({ type: 'setMean', mean }, { type: 'setSd', sd }, { type: 'setA', a: mean - count * sd }, { type: 'setB', b: mean + count * sd })).probability;
    expect(around(2)).toBeCloseTo(0.9545, 3);
    expect(around(3)).toBeCloseTo(0.9973, 3);
  });
});
