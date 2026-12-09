import { describe, expect, it } from 'vitest';
import { normalizeSearchText, searchItems, type SearchItem } from '../../src/data/searchIndex';

const SAMPLE: SearchItem[] = [
  {
    kind: 'lesson',
    title: 'k-means',
    subtitle: 'Unsupervised learning · Sort points into k groups by moving group centres.',
    url: '/topics/unsupervised/k-means/',
    keywords: 'unsupervised k-means clustering',
  },
  {
    kind: 'heading',
    title: '1. The distance to the closest centre',
    subtitle: 'k-means (Unsupervised learning)',
    url: '/topics/unsupervised/k-means/#1-the-distance-to-the-closest-centre',
  },
  {
    kind: 'glossary',
    title: 'R² (R-squared)',
    subtitle: 'The share of variance explained by the model.',
    url: '/glossary/#r-squared',
    keywords: 'r-squared',
  },
  {
    kind: 'checklist',
    title: 'Population vs sample',
    subtitle: 'Descriptive statistics · Strong understanding · You can: explain n - 1 Bessel correction',
    url: '/checklist/#topic-population-vs-sample',
    keywords: 'population-vs-sample essential',
  },
  {
    kind: 'formula',
    title: '2. KL divergence and its asymmetry',
    subtitle: 'Information theory · KL divergence equals zero only when P and Q agree everywhere.',
    url: '/formulas/#advanced-information-theory--2',
    keywords: 'kl divergence formula equation',
  },
];

describe('searchIndex', () => {
  it('normalizes accents, superscripts and dashes cleanly', () => {
    expect(normalizeSearchText('R² — n − 1')).toBe('r2 - n - 1');
    expect(normalizeSearchText('  Naive   Bayes! ')).toBe('naive bayes');
  });

  it('returns empty results for blank or non-alphanumeric queries', () => {
    expect(searchItems(SAMPLE, '')).toEqual([]);
    expect(searchItems(SAMPLE, '   ---  ')).toEqual([]);
  });

  it('ranks exact lesson title matches first and supports dehyphenated queries', () => {
    const byHyphen = searchItems(SAMPLE, 'k-means');
    expect(byHyphen[0]?.url).toBe('/topics/unsupervised/k-means/');
    const withoutHyphen = searchItems(SAMPLE, 'kmeans');
    expect(withoutHyphen[0]?.url).toBe('/topics/unsupervised/k-means/');
  });

  it('matches superscript math notation and multi-token subtitle queries', () => {
    expect(searchItems(SAMPLE, 'r2')[0]?.url).toBe('/glossary/#r-squared');
    expect(searchItems(SAMPLE, 'bessel n 1')[0]?.url).toBe('/checklist/#topic-population-vs-sample');
  });

  it('respects the result limit', () => {
    expect(searchItems(SAMPLE, 'the', 2)).toHaveLength(2);
  });
});
