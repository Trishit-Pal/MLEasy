import { describe, expect, test } from 'vitest';
import fixture from '../fixtures/statistics.json';
import {
  areaUnder,
  arrangements,
  betaPdf,
  binomialPmf,
  chanceAtMost,
  chanceBetween,
  choose,
  curveOf,
  exponentialCdf,
  exponentialPdf,
  gammaPdf,
  geometricPmf,
  logGamma,
  meanOf,
  meanOfContinuous,
  pmfBars,
  poissonPmf,
  sampleContinuous,
  uniformCdf,
  uniformPdf,
  varianceOfContinuous,
  varianceOfDistribution,
  type Continuous,
  type Discrete,
} from '../../src/ml/distributions';

// The numbers come from math.perm, math.comb, math.lgamma, scipy.special.gammaln and scipy.stats.bernoulli, binom, geom
// and poisson (scripts/fixtures/statistics.py). The script also checks SciPy against the plain formulas.
// scipy.stats.geom counts the tries up to and including the first success, so its first value is k = 1, as here.

type Setting = {
  kind: Discrete['kind'];
  n?: number;
  p?: number;
  rate?: number;
  ks: number[];
  pmf: number[];
  cdf: number[];
  mean: number;
  variance: number;
  lastK: number;
  cutOff: number;
};
const { logGamma: logGammaRef, counting, settings } = fixture.discrete as unknown as {
  logGamma: { x: number; value: number }[];
  counting: { n: number; k: number; arrangements: number; combinations: number }[];
  settings: Setting[];
};

const describeSetting = (s: Setting) =>
  s.kind === 'binomial' ? `binomial n = ${s.n}, p = ${s.p}` : s.kind === 'poisson' ? `Poisson rate ${s.rate}` : `${s.kind} p = ${s.p}`;

function distributionOf(s: Setting): Discrete {
  switch (s.kind) {
    case 'bernoulli':
      return { kind: 'bernoulli', p: s.p! };
    case 'binomial':
      return { kind: 'binomial', n: s.n!, p: s.p! };
    case 'geometric':
      return { kind: 'geometric', p: s.p! };
    case 'poisson':
      return { kind: 'poisson', rate: s.rate! };
  }
}

function pmfOf(d: Discrete, k: number): number {
  switch (d.kind) {
    case 'bernoulli':
      return binomialPmf(k, 1, d.p);
    case 'binomial':
      return binomialPmf(k, d.n, d.p);
    case 'geometric':
      return geometricPmf(k, d.p);
    case 'poisson':
      return poissonPmf(k, d.rate);
  }
}

const sum = (values: number[]) => values.reduce((total, v) => total + v, 0);
const relativelyClose = (actual: number, expected: number, digits = 12) =>
  expect(Math.abs(actual - expected) / Math.max(1, Math.abs(expected))).toBeLessThan(10 ** -digits);

describe('logGamma', () => {
  test.each(logGammaRef)('agrees with math.lgamma and scipy.special.gammaln at x = $x', ({ x, value }) => {
    relativelyClose(logGamma(x), value);
  });

  test('is not defined for x of 0 or less, or for a value that is not a number', () => {
    for (const x of [0, -1, Number.NaN, Number.POSITIVE_INFINITY]) expect(() => logGamma(x)).toThrow(RangeError);
  });
});

describe('counting', () => {
  test.each(counting)('arrangements and combinations of $k out of $n agree with math.perm and math.comb', ({ n, k, arrangements: perm, combinations: comb }) => {
    relativelyClose(arrangements(n, k), perm);
    relativelyClose(choose(n, k), comb);
  });

  test('the small cases of the lesson, exactly', () => {
    expect(arrangements(5, 3)).toBe(60);
    expect(choose(5, 3)).toBe(10);
    expect(arrangements(4, 4)).toBe(24);
    expect(choose(5, 2)).toBe(choose(5, 3));
  });

  test('there is no way to pick more than there is, or fewer than none', () => {
    expect(choose(5, 6)).toBe(0);
    expect(choose(5, -1)).toBe(0);
    expect(arrangements(5, 6)).toBe(0);
    expect(arrangements(5, -1)).toBe(0);
  });

  test('picking nothing, or everything, can be done in one way', () => {
    expect(choose(0, 0)).toBe(1);
    expect(choose(7, 0)).toBe(1);
    expect(choose(7, 7)).toBe(1);
    expect(arrangements(7, 0)).toBe(1);
  });

  test('the arrangements of k out of n are the combinations times the k! orders of the k things', () => {
    expect(arrangements(10, 3)).toBe(choose(10, 3) * 6);
  });
});

describe.each(settings)('$kind, compared with SciPy', (s) => {
  const d = distributionOf(s);
  const { bars, cutOff } = pmfBars(d);

  test(`${describeSetting(s)}: the chance of each k (within 1e-9)`, () => {
    s.ks.forEach((k, i) => expect(Math.abs(pmfOf(d, k) - s.pmf[i])).toBeLessThan(1e-9));
  });

  test(`${describeSetting(s)}: the chance of at most k (within 1e-9)`, () => {
    s.ks.forEach((k, i) => expect(Math.abs(chanceAtMost(d, k) - s.cdf[i])).toBeLessThan(1e-9));
  });

  test(`${describeSetting(s)}: mean and variance`, () => {
    relativelyClose(meanOf(d), s.mean);
    relativelyClose(varianceOfDistribution(d), s.variance);
  });

  test(`${describeSetting(s)}: the bars stop where SciPy says (the first k with a chance left over below 0.000001)`, () => {
    expect(bars[bars.length - 1].k).toBe(s.lastK);
    expect(Math.abs(cutOff - s.cutOff)).toBeLessThan(1e-9);
  });
});

describe('pmfBars', () => {
  const ENDS: Discrete[] = [
    { kind: 'bernoulli', p: 0 },
    { kind: 'bernoulli', p: 1 },
    ...[0, 0.01, 0.5, 0.99, 1].flatMap((p) => [1, 2, 100].map((n): Discrete => ({ kind: 'binomial', n, p }))),
    ...[0.01, 0.5, 1].map((p): Discrete => ({ kind: 'geometric', p })),
    ...[0.1, 1, 30].map((rate): Discrete => ({ kind: 'poisson', rate })),
  ];

  test.each(ENDS.map((d) => [JSON.stringify(d), d] as const))('%s: every value is finite and the bars plus the cut-off share add up to 1 (within 1e-9)', (_, d) => {
    const { bars, cutOff } = pmfBars(d);
    expect(bars.length).toBeGreaterThan(0);
    for (const bar of bars) {
      expect(Number.isInteger(bar.k)).toBe(true);
      expect(Number.isFinite(bar.chance)).toBe(true);
      expect(bar.chance).toBeGreaterThanOrEqual(0);
      expect(bar.chance).toBeLessThanOrEqual(1);
    }
    expect(Number.isFinite(cutOff)).toBe(true);
    expect(cutOff).toBeGreaterThanOrEqual(0);
    expect(cutOff).toBeLessThan(1e-6);
    expect(Math.abs(sum(bars.map((bar) => bar.chance)) + cutOff - 1)).toBeLessThan(1e-9);
  });

  test('the k values run one by one from the first possible value: 0, or 1 for the geometric', () => {
    expect(pmfBars({ kind: 'bernoulli', p: 0.3 }).bars.map((bar) => bar.k)).toEqual([0, 1]);
    expect(pmfBars({ kind: 'geometric', p: 0.5 }).bars[0].k).toBe(1);
    const ks = pmfBars({ kind: 'poisson', rate: 3 }).bars.map((bar) => bar.k);
    expect(ks).toEqual(ks.map((_, i) => i));
  });

  test('a Bernoulli try has two bars with the chances 1 − p and p', () => {
    const { bars, cutOff } = pmfBars({ kind: 'bernoulli', p: 0.3 });
    expect(bars.map((bar) => bar.chance)).toEqual([expect.closeTo(0.7, 12), expect.closeTo(0.3, 12)]);
    expect(cutOff).toBe(0);
  });

  test('a binomial with p = 0 is one bar at 0 with all the chance, and with p = 1 all the chance sits on k = n', () => {
    expect(pmfBars({ kind: 'binomial', n: 100, p: 0 }).bars).toEqual([{ k: 0, chance: 1 }]);
    const { bars } = pmfBars({ kind: 'binomial', n: 100, p: 1 });
    expect(bars).toHaveLength(101);
    expect(bars[100].chance).toBe(1);
    expect(sum(bars.slice(0, 100).map((bar) => bar.chance))).toBe(0);
  });

  test('a geometric with p = 1 ends at its first try', () => {
    const { bars, cutOff } = pmfBars({ kind: 'geometric', p: 1 });
    expect(bars).toEqual([{ k: 1, chance: 1 }]);
    expect(cutOff).toBe(0);
  });

  test('a geometric with the smallest chance, 0.01, has about 1,400 bars: a long tail, still finite', () => {
    const { bars } = pmfBars({ kind: 'geometric', p: 0.01 });
    expect(bars.length).toBeGreaterThan(1300);
    expect(bars.length).toBeLessThan(1500);
  });

  test('the same distribution always gives the same bars', () => {
    const d: Discrete = { kind: 'poisson', rate: 12.5 };
    expect(pmfBars(d)).toEqual(pmfBars(d));
  });

  test('a setting outside the range is refused, not drawn', () => {
    const refused: Discrete[] = [
      { kind: 'bernoulli', p: 1.5 },
      { kind: 'bernoulli', p: -0.1 },
      { kind: 'binomial', n: 0, p: 0.5 },
      { kind: 'binomial', n: 2.5, p: 0.5 },
      { kind: 'binomial', n: 10, p: Number.NaN },
      { kind: 'geometric', p: 0 },
      { kind: 'poisson', rate: -1 },
      { kind: 'poisson', rate: Number.POSITIVE_INFINITY },
    ];
    for (const d of refused) expect(() => pmfBars(d), JSON.stringify(d)).toThrow(RangeError);
  });
});

describe('the chances of single values', () => {
  test('a value outside the possible values has chance 0', () => {
    expect(binomialPmf(-1, 10, 0.3)).toBe(0);
    expect(binomialPmf(11, 10, 0.3)).toBe(0);
    expect(binomialPmf(2.5, 10, 0.3)).toBe(0);
    expect(geometricPmf(0, 0.3)).toBe(0);
    expect(geometricPmf(1.5, 0.3)).toBe(0);
    expect(poissonPmf(-1, 3)).toBe(0);
    expect(poissonPmf(0.5, 3)).toBe(0);
  });

  test('the hand calculations of the lesson', () => {
    expect(binomialPmf(3, 10, 0.3)).toBeCloseTo(0.266827932, 12);
    expect(geometricPmf(4, 0.3)).toBeCloseTo(0.1029, 12);
    expect(poissonPmf(2, 3)).toBeCloseTo(0.2240418077, 9);
  });

  test('a rate of 0 means no events at all', () => {
    expect(poissonPmf(0, 0)).toBe(1);
    expect(poissonPmf(1, 0)).toBe(0);
  });

  test('a Poisson with many tries and a small chance is close to the binomial with the same mean', () => {
    expect(Math.abs(binomialPmf(2, 1000, 0.003) - poissonPmf(2, 3))).toBeLessThan(5e-4);
    expect(Math.abs(binomialPmf(2, 100, 0.03) - poissonPmf(2, 3))).toBeLessThan(2e-3);
  });
});

describe('chanceAtMost', () => {
  test('is 0 below the first possible value', () => {
    expect(chanceAtMost({ kind: 'binomial', n: 10, p: 0.3 }, -1)).toBe(0);
    expect(chanceAtMost({ kind: 'geometric', p: 0.3 }, 0)).toBe(0);
    expect(chanceAtMost({ kind: 'poisson', rate: 3 }, -0.5)).toBe(0);
  });

  test('is 1 beyond the last possible value of a finite distribution', () => {
    expect(chanceAtMost({ kind: 'bernoulli', p: 0.3 }, 1)).toBe(1);
    expect(chanceAtMost({ kind: 'binomial', n: 10, p: 0.3 }, 10)).toBe(1);
    expect(chanceAtMost({ kind: 'binomial', n: 10, p: 0.3 }, 500)).toBe(1);
  });

  test('is 1, within the cut-off share of 0.000001, beyond the last bar of a Poisson and of a geometric', () => {
    for (const d of [{ kind: 'poisson', rate: 30 }, { kind: 'geometric', p: 0.01 }, { kind: 'poisson', rate: 0.1 }] as Discrete[]) {
      const last = pmfBars(d).bars.at(-1)!.k;
      for (const k of [last, last + 1, last + 50, 100_000]) {
        const chance = chanceAtMost(d, k);
        expect(chance).toBeLessThanOrEqual(1);
        expect(chance).toBeGreaterThan(1 - 1e-6);
      }
    }
  });

  test('a number with decimals counts as the whole number below it', () => {
    const d: Discrete = { kind: 'binomial', n: 10, p: 0.3 };
    expect(chanceAtMost(d, 3.9)).toBe(chanceAtMost(d, 3));
  });

  test('never goes down as k grows', () => {
    const d: Discrete = { kind: 'poisson', rate: 7.5 };
    let before = 0;
    for (let k = 0; k <= 40; k++) {
      const now = chanceAtMost(d, k);
      expect(now).toBeGreaterThanOrEqual(before);
      before = now;
    }
  });

  test('the hand calculations of the lesson', () => {
    expect(chanceAtMost({ kind: 'binomial', n: 10, p: 0.3 }, 3)).toBeCloseTo(0.6496107184, 10);
    expect(chanceAtMost({ kind: 'geometric', p: 0.3 }, 4)).toBeCloseTo(0.7599, 12);
    expect(chanceAtMost({ kind: 'poisson', rate: 3 }, 2)).toBeCloseTo(0.4231900811, 9);
  });

  test('a value that is not a number is refused', () => {
    expect(() => chanceAtMost({ kind: 'poisson', rate: 3 }, Number.NaN)).toThrow(RangeError);
  });
});

type ContinuousSetting = {
  kind: Continuous['kind'];
  a?: number;
  b?: number;
  rate?: number;
  shape?: number;
  xs: number[];
  pdf: number[];
  cdf: number[];
  mean: number;
  variance: number;
  intervals: { low: number; high: number; area: number }[];
};

const continuousSettings = fixture.continuous.settings as unknown as ContinuousSetting[];

function continuousOf(s: ContinuousSetting): Continuous {
  switch (s.kind) {
    case 'uniform':
      return { kind: 'uniform', a: s.a!, b: s.b! };
    case 'exponential':
      return { kind: 'exponential', rate: s.rate! };
    case 'gamma':
      return { kind: 'gamma', shape: s.shape!, rate: s.rate! };
    case 'beta':
      return { kind: 'beta', a: s.a!, b: s.b! };
  }
}

function continuousPdfOf(c: Continuous, x: number): number {
  switch (c.kind) {
    case 'uniform':
      return uniformPdf(x, c.a, c.b);
    case 'exponential':
      return exponentialPdf(x, c.rate);
    case 'gamma':
      return gammaPdf(x, c.shape, c.rate);
    case 'beta':
      return betaPdf(x, c.a, c.b);
  }
}

describe('continuous distributions, compared with SciPy', () => {
  test.each(continuousSettings)('$kind agrees on pdf, mean, variance and interval areas', (s) => {
    const c = continuousOf(s);
    s.xs.forEach((x, i) => {
      const got = continuousPdfOf(c, x);
      expect(Number.isFinite(got)).toBe(true);
      expect(Math.abs(got - s.pdf[i])).toBeLessThan(1e-9);
    });
    if (c.kind === 'uniform') {
      s.xs.forEach((x, i) => expect(Math.abs(uniformCdf(x, c.a, c.b) - s.cdf[i])).toBeLessThan(1e-9));
    } else if (c.kind === 'exponential') {
      s.xs.forEach((x, i) => expect(Math.abs(exponentialCdf(x, c.rate) - s.cdf[i])).toBeLessThan(1e-9));
    }
    expect(Math.abs(meanOfContinuous(c) - s.mean)).toBeLessThan(1e-9);
    expect(Math.abs(varianceOfContinuous(c) - s.variance)).toBeLessThan(1e-9);

    const tol = c.kind === 'uniform' || c.kind === 'exponential' ? 1e-9 : 1e-6;
    for (const { low, high, area } of s.intervals) {
      expect(Math.abs(chanceBetween(c, low, high) - area)).toBeLessThan(tol);
    }
  });

  test('areaUnder integrates smooth curves accurately with Simpson rule', () => {
    expect(areaUnder((x) => x * x, 0, 1)).toBeCloseTo(1 / 3, 9);
    expect(areaUnder((x) => gammaPdf(x, 3, 1), 0, 5)).toBeCloseTo(chanceBetween({ kind: 'gamma', shape: 3, rate: 1 }, 0, 5), 6);
    expect(areaUnder((x) => x, 2, 2)).toBe(0);
    expect(areaUnder((x) => x, 3, 1)).toBe(0);
  });

  test('curveOf returns finite points for slider extremes and refuses invalid settings', () => {
    const extremes: Continuous[] = [
      { kind: 'uniform', a: -5, b: 5 },
      { kind: 'uniform', a: 4.9, b: 5 },
      { kind: 'exponential', rate: 0.2 },
      { kind: 'exponential', rate: 3 },
      { kind: 'gamma', shape: 1, rate: 0.2 },
      { kind: 'gamma', shape: 10, rate: 3 },
      { kind: 'beta', a: 1, b: 1 },
      { kind: 'beta', a: 1, b: 20 },
      { kind: 'beta', a: 20, b: 1 },
      { kind: 'beta', a: 20, b: 20 },
    ];
    for (const c of extremes) {
      const pts = curveOf(c);
      expect(pts).toHaveLength(c.kind === 'uniform' ? 6 : 241);
      expect(pts.every((p) => Number.isFinite(p.x) && Number.isFinite(p.y) && p.y >= 0)).toBe(true);
    }
    const narrowBox = curveOf({ kind: 'uniform', a: 4.9, b: 5 });
    expect(narrowBox.slice(1, 5)).toEqual([
      { x: 4.9, y: 0 },
      { x: 4.9, y: 1 / (5 - 4.9) },
      { x: 5, y: 1 / (5 - 4.9) },
      { x: 5, y: 0 },
    ]);
    expect(() => uniformPdf(0, 2, 2)).toThrow(RangeError);
    expect(() => exponentialPdf(0, 0)).toThrow(RangeError);
    expect(() => gammaPdf(1, 0.5, 1)).toThrow(RangeError);
    expect(() => betaPdf(0.5, 0.5, 2)).toThrow(RangeError);
  });

  test('sampleContinuous produces seeded values inside each distribution support', () => {
    const unif = sampleContinuous({ kind: 'uniform', a: -2, b: 3 }, 200, 1);
    expect(unif).toHaveLength(200);
    expect(unif.every((v) => v >= -2 && v <= 3)).toBe(true);
    expect(sampleContinuous({ kind: 'beta', a: 2, b: 5 }, 100, 7)).toEqual(sampleContinuous({ kind: 'beta', a: 2, b: 5 }, 100, 7));
    expect(sampleContinuous({ kind: 'beta', a: 2, b: 5 }, 200, 7).every((v) => v >= 0 && v <= 1)).toBe(true);
    expect(sampleContinuous({ kind: 'gamma', shape: 2.5, rate: 1.5 }, 200, 3).every((v) => Number.isFinite(v) && v >= 0)).toBe(true);
  });
});
