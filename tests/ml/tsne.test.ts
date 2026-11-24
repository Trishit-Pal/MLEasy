import { readFileSync } from 'node:fs';
import { describe, expect, test } from 'vitest';
import manyInputs from '../../src/data/datasets/many-inputs.json';
import { pca, project } from '../../src/ml/pca';
import { TSNE_ITERATIONS, conditionalAffinities, effectivePerplexity, pairwiseAffinities, runTsne, trustworthiness } from '../../src/ml/tsne';
import fixture from '../fixtures/unsupervised.json';

const GROUPS = manyInputs.groups8;
const DIGITS = manyInputs.digits;
const last = <T>(items: T[]) => items[items.length - 1];
const sum = (values: number[]) => values.reduce((total, v) => total + v, 0);

/** For how many points the closest other point in the picture belongs to the same known group. */
function neighbourAgreement(layout: { x: number; y: number }[], truth: number[]): number {
  let same = 0;
  layout.forEach((p, i) => {
    let best = -1;
    let bestDistance = Infinity;
    layout.forEach((q, j) => {
      const distance = (p.x - q.x) ** 2 + (p.y - q.y) ** 2;
      if (j !== i && distance < bestDistance) {
        best = j;
        bestDistance = distance;
      }
    });
    if (truth[best] === truth[i]) same++;
  });
  return same / layout.length;
}

describe('who counts as a neighbour: the affinities', () => {
  const rows = GROUPS.rows.slice(0, 40);

  test('for every point they add up to 1, a point is not its own neighbour, and the number of real neighbours is the perplexity', () => {
    const conditional = conditionalAffinities(rows, 10);
    conditional.forEach((row, i) => {
      expect(sum(row)).toBeCloseTo(1, 9);
      expect(row[i]).toBe(0);
      const entropy = -row.reduce((total, p) => total + (p > 0 ? p * Math.log2(p) : 0), 0);
      expect(2 ** entropy).toBeCloseTo(10, 2); // perplexity = 2 to the power of the entropy
    });
  });

  test('a closer point always gets a bigger share than a point that is farther away', () => {
    const conditional = conditionalAffinities(rows, 10);
    const distance = (a: number[], b: number[]) => a.reduce((total, v, k) => total + (v - b[k]) ** 2, 0);
    const order = rows.map((_, j) => j).filter((j) => j !== 0).sort((a, b) => distance(rows[0], rows[a]) - distance(rows[0], rows[b]));
    for (let k = 1; k < order.length; k++) expect(conditional[0][order[k]]).toBeLessThanOrEqual(conditional[0][order[k - 1]] + 1e-15);
  });

  test('the table used for the picture is the same in both directions and adds up to 1 in total', () => {
    const table = pairwiseAffinities(rows, 10);
    expect(sum(table.flat())).toBeCloseTo(1, 9);
    for (let i = 0; i < rows.length; i++) for (let j = 0; j < i; j++) expect(table[i][j]).toBeCloseTo(table[j][i], 15);
  });

  test('a perplexity that is too big for the data is brought down, and a tiny one up (Review Focus 5)', () => {
    expect(effectivePerplexity(150, 30)).toBe(30);
    expect(effectivePerplexity(150, 500)).toBeCloseTo(149 / 3, 9);
    expect(effectivePerplexity(150, 0)).toBe(2);
    expect(effectivePerplexity(150, NaN)).toBe(2);
    expect(effectivePerplexity(4, 30)).toBe(1);
  });
});

describe('how well a picture keeps the neighbours', () => {
  test.each(fixture.pictures)('agrees with scikit-learn for the PCA picture of $dataset', (expected) => {
    const rows = manyInputs[expected.dataset as 'groups8' | 'digits'].rows;
    const flat = project(rows, pca(rows), 2).map(([x, y]) => ({ x, y }));
    // the digit pictures hold whole numbers, so some distances are exactly equal, and the two programs
    // put such ties in a different order: there the agreement is to 4 decimals, elsewhere to 9
    const digits = expected.dataset === 'digits' ? 4 : 9;
    expect(trustworthiness(rows, flat, 5)).toBeCloseTo(expected.pcaTrustworthiness['5'], digits);
    expect(trustworthiness(rows, flat, 10)).toBeCloseTo(expected.pcaTrustworthiness['10'], digits);
  });

  test('a picture that keeps every neighbour scores 1; a random picture scores about one half', () => {
    const rows = [[0, 0], [1, 0], [2, 0], [3, 0], [4, 0], [5, 0], [6, 0], [7, 0], [8, 0], [9, 0], [10, 0], [11, 0]];
    expect(trustworthiness(rows, rows.map(([x, y]) => ({ x, y })), 2)).toBe(1);
    const shuffled = [5, 0, 9, 2, 11, 7, 1, 10, 3, 8, 4, 6].map((x) => ({ x, y: 0 }));
    expect(trustworthiness(rows, shuffled, 2)).toBeLessThan(0.8);
  });
});

describe('t-SNE', () => {
  const frames = runTsne(GROUPS.rows, { perplexity: 30, seed: 1 });

  test('gives a frame for the start and one for every 10 iterations, each with a place for every row', () => {
    expect(frames.map((frame) => frame.iteration)).toEqual(Array.from({ length: TSNE_ITERATIONS / 10 + 1 }, (_, i) => i * 10));
    for (const frame of frames) {
      expect(frame.layout).toHaveLength(150);
      expect(frame.layout.every((p) => Number.isFinite(p.x) && Number.isFinite(p.y))).toBe(true);
      expect(Number.isFinite(frame.cost)).toBe(true);
    }
  });

  test('starts as a tiny random dot and ends as a picture that keeps the neighbours', () => {
    const spread = (layout: { x: number; y: number }[]) => Math.max(...layout.map((p) => Math.hypot(p.x, p.y)));
    expect(spread(frames[0].layout)).toBeLessThan(0.01);
    expect(spread(last(frames).layout)).toBeGreaterThan(1);
    expect(last(frames).cost).toBeLessThan(frames[0].cost * 0.5);
    expect(trustworthiness(GROUPS.rows, last(frames).layout, 10)).toBeGreaterThan(0.9);
  });

  test('the three groups end up apart: nearly every point has a neighbour of its own group', () => {
    expect(neighbourAgreement(last(frames).layout, GROUPS.truth)).toBeGreaterThan(0.95);
  });

  test('the picture is centred on zero', () => {
    const { layout } = last(frames);
    expect(sum(layout.map((p) => p.x)) / layout.length).toBeCloseTo(0, 6);
    expect(sum(layout.map((p) => p.y)) / layout.length).toBeCloseTo(0, 6);
  });

  test('squares are written as plain multiplications', () => {
    // "x ** 2" can differ in its last digit between slow and optimised code of the same engine. t-SNE magnifies
    // such a difference over 500 iterations, and then the same seed gives another picture.
    const source = readFileSync('src/ml/tsne.ts', 'utf8').replace(/\/\*[\s\S]*?\*\//g, '');
    expect(source).not.toMatch(/\*\*\s*\d|Math\.pow/);
  });

  test('the same seed gives the same picture; another seed gives another one', () => {
    expect(runTsne(GROUPS.rows, { perplexity: 30, seed: 1 })).toEqual(frames);
    expect(last(runTsne(GROUPS.rows, { perplexity: 30, seed: 2 })).layout).not.toEqual(last(frames).layout);
  });

  test('on the digits it keeps the neighbours clearly better than the flat picture of PCA', () => {
    const end = last(runTsne(DIGITS.rows, { perplexity: 30, seed: 1 }));
    const reference = fixture.pictures.find((picture) => picture.dataset === 'digits')!.pcaTrustworthiness['10'];
    expect(trustworthiness(DIGITS.rows, end.layout, 10)).toBeGreaterThan(reference + 0.04);
    expect(neighbourAgreement(end.layout, DIGITS.truth)).toBeGreaterThan(0.9);
  });

  test('both ends of the perplexity, identical rows and tiny tables give finite pictures (Review Focus 5)', () => {
    for (const perplexity of [2, 50, 5000]) {
      const end = last(runTsne(GROUPS.rows.slice(0, 60), { perplexity, seed: 1 }));
      expect(end.layout.every((p) => Number.isFinite(p.x) && Number.isFinite(p.y))).toBe(true);
    }
    const same = Array.from({ length: 12 }, () => [3, 3, 3]);
    expect(last(runTsne(same, { perplexity: 5, seed: 1 })).layout.every((p) => Number.isFinite(p.x) && Number.isFinite(p.y))).toBe(true);
    const twoEqual = [...GROUPS.rows.slice(0, 20), GROUPS.rows[0]];
    expect(last(runTsne(twoEqual, { perplexity: 5, seed: 1 })).layout.every((p) => Number.isFinite(p.x) && Number.isFinite(p.y))).toBe(true);
    expect(runTsne([], { perplexity: 5, seed: 1 })).toEqual([]);
    expect(last(runTsne([[1, 2]], { perplexity: 5, seed: 1 })).layout).toEqual([{ x: 0, y: 0 }]);
    expect(last(runTsne([[1, 2], [3, 4], [9, 9]], { perplexity: 5, seed: 1 })).layout).toHaveLength(3);
  });
});

describe('points that are far from every other point', () => {
  // exp(−distance) is exactly 0 in the computer once the squared distance passes about 745
  const farApart = [[0], [31.7], [63.4], [200], [400], [600], [800]];

  test('the closest points still get almost all of the share', () => {
    const shares = conditionalAffinities(farApart, 2);
    expect(sum(shares[0])).toBeCloseTo(1, 9);
    expect(shares[0][1]).toBeGreaterThan(0.5);
    expect(shares[0][1]).toBeGreaterThan(shares[0][2]);
    expect(shares[0][6]).toBeLessThan(0.001);
  });

  test('every row of the digits data reaches the perplexity that was asked for', () => {
    const shares = conditionalAffinities(DIGITS.rows, 30);
    const perplexities = shares.map((row) => Math.exp(-sum(row.filter((p) => p > 0).map((p) => p * Math.log(p)))));
    expect(Math.max(...perplexities)).toBeLessThan(30.01);
    expect(Math.min(...perplexities)).toBeGreaterThan(29.99);
  });
});
