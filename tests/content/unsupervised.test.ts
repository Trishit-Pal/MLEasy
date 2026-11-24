// The texts of the Unsupervised learning lessons: statements that were false or unexplained must not come back.
import { readFileSync } from 'node:fs';
import { describe, expect, test } from 'vitest';
import { GLOSSARY as glossary } from '../../src/data/glossary';

const lesson = (slug: string) => readFileSync(`src/content/topics/unsupervised/${slug}.mdx`, 'utf8').replace(/\r\n/g, '\n').replace(/\s+/g, ' ');
const python = (path: string) => readFileSync(`python/${path}`, 'utf8');

describe('t-SNE lesson: the neighbour score is not "the share of the neighbours that is kept"', () => {
  const text = lesson('tsne-umap');

  test('no sentence says that a picture keeps N% of the neighbours', () => {
    expect(text).not.toMatch(/keeps (about )?[0-9.]+% of the neighbours/);
    expect(text).not.toMatch(/% of the neighbours are kept/);
    expect(text).not.toMatch(/half of the neighbours are right/);
    expect(text).not.toMatch(/keeps 0\.913 of the neighbours/);
    expect(python('tsne-umap/library.py')).not.toContain('neighbours kept');
    expect(python('tsne-umap/library.out.txt')).not.toContain('neighbours kept');
  });

  test('the score is explained: what it asks, and that a random picture scores about 0.5', () => {
    expect(text).toContain('neighbour score');
    expect(text).toMatch(/random (places|picture)[^.]*0\.5/);
    expect(glossary['neighbour-score']).toBeDefined();
  });

  test('the output for perplexity 2 is talked about, and the difference to the playground is named', () => {
    expect(text).toContain('0.981');
  });

  test('the formulas have an example with numbers, the logarithm is explained, and jargon is linked', () => {
    expect(text).toContain('0.607'); // the bell at distance 1
    expect(text).toMatch(/\\ln 10 = 0\.023/);
    expect(text).toContain('natural logarithm');
    expect(text).toContain('<Term id="gradient-descent">');
    expect(text).toContain('<Term id="momentum">');
    expect(text).not.toContain('No (random start) | No (random start)');
  });
});

describe('Gaussian mixtures lesson', () => {
  const text = lesson('gaussian-mixtures');

  test('the spread is the square root of the mean squared distance', () => {
    expect(text).toMatch(/spread is the square root/);
  });

  test('log-likelihood and BIC are explained where they first appear, and are in the glossary', () => {
    const firstUse = text.indexOf('log-likelihood');
    expect(text.slice(firstUse - 30, firstUse + 40)).toContain('<Term id="log-likelihood">');
    expect(text).toContain('<Term id="bic">');
    expect(glossary['log-likelihood']).toBeDefined();
    expect(glossary.bic).toBeDefined();
    expect(text).toContain('<Term id="standard-deviation">');
  });

  test('no idioms', () => {
    for (const phrase of ['chicken and the egg', 'holds them to', 'worth their cost', 'make up for']) expect(text).not.toContain(phrase);
  });
});

describe('PCA lesson', () => {
  const text = lesson('pca');

  test('"spread" is tied to the variance once, and the glossary says the same', () => {
    expect(text).toContain('<Term id="variance">');
    expect(glossary.covariance.meaning).toContain('variance');
    expect(glossary['explained-variance'].meaning).toContain('variance');
  });

  test('0.237 is not called the spread of the dropped direction, which the same output prints as 0.239', () => {
    expect(text).not.toContain('That is the spread of the dropped direction.');
    expect(text).toContain('0.239');
  });

  test('the centred point is named as such, and jargon is linked at its first use', () => {
    expect(text).not.toContain('How far does the point $(2, 1)$ lie');
    const steps = text.slice(text.indexOf('## How it works'), text.indexOf('## The math'));
    expect(steps).toContain('<Term id="covariance">');
    expect(steps).toContain('<Term id="eigenvector">');
    expect(text).toContain('<Term id="outlier">');
    expect(text).not.toContain('96.3% again');
  });
});

describe('the other lessons', () => {
  test('k-means: the sizes of the found groups are given in the order of the groups they belong to', () => {
    const text = lesson('k-means');
    expect(text).not.toContain('K-means finds 34, 35 and 41');
    expect(text).toContain('41, 34 and 35');
    expect(text).toContain('<Term id="outlier">');
    expect(text).not.toContain('only so many ways');
  });

  test('DBSCAN: the groups of the "tight and loose" data have the same names as in the k-means lesson', () => {
    const text = lesson('dbscan');
    expect(text).not.toContain('the two loose groups');
    expect(text).not.toContain('melt into');
  });

  test('anomaly detection: the transpose sign is explained, the formula has an example, and the note on scaling is right', () => {
    const text = lesson('anomaly-detection');
    expect(text).toMatch(/\\top/);
    expect(text).toContain('transpose');
    expect(text).toContain('2.24');
    expect(text).not.toContain('The isolation forest does not need it, but distances do.');
    expect(text).toContain('<Term id="covariance">');
    expect(text).not.toContain('level or upright');
    expect(text).toContain('limit'); // a tree stops after a fixed number of cuts, as the playground now says
  });

  test('hierarchical clustering: no idioms', () => {
    const text = lesson('hierarchical-clustering');
    for (const phrase of ['memory-hungry', 'rests on']) expect(text).not.toContain(phrase);
  });
});
