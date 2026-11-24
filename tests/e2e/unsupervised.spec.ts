import { expect, test } from '@playwright/test';
import { clickInGraph, openPlayground } from './helpers';

// The lessons of the Unsupervised learning section.
const base = '/topics/unsupervised/';
const twoColumns = ['height,weight', ...Array.from({ length: 12 }, (_, i) => `${150 + 3 * i},${50 + ((i * 7) % 11) * 2}`)].join('\n');

test.describe('k-means lesson', () => {
  const url = '/topics/unsupervised/k-means/';

  test('the run can be stepped through: centres placed, points assigned, centres moved, finished', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const label = playground.locator('.playback-label');
    const readout = playground.locator('.playground-readout');
    await expect(label).toHaveText('Step 3 of 3 · Finished: no point changed its group.');
    await expect(readout).toContainText('Inertia: 78.4 · points in the groups: 30, 30, 30');
    await expect(readout).toContainText('The best of several starts reaches an inertia of 78.4.');

    await playground.getByRole('button', { name: 'First', exact: true }).click();
    await expect(label).toHaveText('Step 0 of 3 · Start: the centres are placed. No point has a group yet.');
    await expect(readout).toContainText('Inertia: 177 · points in the groups: none yet');

    await playground.getByRole('button', { name: 'Next', exact: true }).click();
    await expect(label).toHaveText('Step 1 of 3 · Every point goes to its closest centre.');
    await playground.getByRole('button', { name: 'Next', exact: true }).click();
    await expect(label).toHaveText('Step 2 of 3 · Every centre moves to the middle of its points.');
    await expect(readout).toContainText('Inertia: 78.4');
  });

  test('an unlucky start gets stuck and the page says so; the careful start and Reset bring the good answer back', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const readout = playground.locator('.playground-readout');
    const newStart = playground.getByRole('button', { name: 'New random start' });
    await newStart.click();
    await newStart.click();
    await expect(readout).toContainText('Inertia: 78.4');
    await newStart.click();
    await expect(readout).toContainText('Inertia: 511 · points in the groups: 13, 60, 17');
    await expect(readout).toContainText('This start ends in a worse answer. Other starts reach an inertia of 78.4.');

    await playground.getByLabel('First centres', { exact: true }).selectOption('plusplus');
    await expect(readout).toContainText('Inertia: 78.4 · points in the groups: 30, 30, 30');

    await newStart.click();
    await playground.getByRole('button', { name: 'Reset', exact: true }).click();
    await expect(playground.locator('.playback-label')).toHaveText('Step 3 of 3 · Finished: no point changed its group.');
    await expect(playground.getByLabel('First centres', { exact: true })).toHaveValue('random');
  });

  test('other numbers of groups and other data work without broken numbers', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const readout = playground.locator('.playground-readout');
    await playground.locator('#k-slider-input').fill('2');
    await expect(readout).toContainText('Inertia: 518 · points in the groups: 60, 30');
    await playground.locator('#k-slider-input').fill('6');
    await playground.getByLabel('Data', { exact: true }).selectOption('rings');
    await expect(playground.locator('.playback-label')).toContainText('Finished');
    await playground.locator('#k-slider-input').fill('1');
    await expect(readout).toContainText('points in the groups: 100');
    await expect(playground).not.toContainText('NaN');
  });

  test('k-means: a long file is thinned to 200 points, and the page says so', async ({ page }) => {
    const playground = await openPlayground(page, `${base}k-means/`);
    await playground.getByLabel('Data', { exact: true }).selectOption('csv');
    const long = ['a,b', ...Array.from({ length: 500 }, (_, i) => `${i % 23},${(i * 7) % 31}`)].join('\n');
    await playground.locator('input[type="file"]').setInputFiles({ name: 'long.csv', mimeType: 'text/csv', buffer: Buffer.from(long) });
    await expect(playground.locator('.playground-note').filter({ hasText: 'This graph uses 200 of the rows, taken evenly from the whole file.' })).toHaveCount(1);
    await expect(playground).not.toContainText('NaN');
  });
});

test.describe('hierarchical clustering lesson', () => {
  const url = '/topics/unsupervised/hierarchical-clustering/';

  test('the joins can be played back from "every point alone", and the readout shows the jump before the next join', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const label = playground.locator('.playback-label');
    const readout = playground.locator('.playground-readout');
    await expect(label).toHaveText('Join 87 of 89 · 3 clusters left · The two closest clusters were joined (distance 1.78).');
    await expect(readout).toContainText('3 clusters · points in the biggest ones: 30, 30, 30');
    await expect(readout).toContainText('Last join at a distance of 1.78 · the next join would be at 5.51');
    await expect(playground.getByRole('heading', { name: 'The tree of joins (dendrogram)' })).toBeVisible();

    await playground.getByRole('button', { name: 'First', exact: true }).click();
    await expect(label).toHaveText('Join 0 of 89 · 90 clusters left · Every point is its own cluster. No join has been made.');
    await expect(readout).toContainText('No join yet · the next join would be at 0.0212');

    await playground.getByRole('button', { name: 'Last', exact: true }).click();
    await expect(label).toHaveText('Join 89 of 89 · 1 cluster left · All the points are in one cluster.');
    await expect(readout).toContainText('1 cluster · points in the biggest ones: 90');
  });

  test('the cut and the linkage change the clusters; single linkage finds the two half moons', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const readout = playground.locator('.playground-readout');
    const linkage = playground.getByLabel('Distance between two clusters (linkage)', { exact: true });
    await playground.locator('#clusters-slider-input').fill('2');
    await expect(readout).toContainText('2 clusters · points in the biggest ones: 60, 30');

    await playground.getByLabel('Data', { exact: true }).selectOption('moons');
    await expect(readout).toContainText('points in the biggest ones: 62, 38');
    await linkage.selectOption('single');
    await expect(readout).toContainText('points in the biggest ones: 50, 50');
    await linkage.selectOption('ward');
    await expect(readout).toContainText('points in the biggest ones: 54, 46');
    await expect(playground).not.toContainText('NaN');

    await playground.getByRole('button', { name: 'Reset', exact: true }).click();
    await expect(readout).toContainText('3 clusters · points in the biggest ones: 30, 30, 30');
    await expect(linkage).toHaveValue('average');
  });

  test('hierarchical clustering: a click adds a point, and Reset while the playback runs stops it at the start picture', async ({ page }) => {
    const playground = await openPlayground(page, `${base}hierarchical-clustering/`);
    const label = playground.locator('.playback-label');
    await expect(label).toContainText('Join 87 of 89 · 3 clusters left');
    await clickInGraph(page, playground, 0.5, 0.5);
    await expect(label).toContainText('Join 88 of 90 · 3 clusters left');

    await playground.getByRole('button', { name: 'Reset', exact: true }).click();
    await playground.getByRole('button', { name: 'First', exact: true }).click();
    await playground.getByRole('button', { name: 'Play', exact: true }).click();
    await expect(label).not.toContainText('Join 0 of 89');
    await playground.getByRole('button', { name: 'Reset', exact: true }).click();
    await expect(label).toContainText('Join 87 of 89 · 3 clusters left');
    await page.waitForTimeout(1500); // a playback that was still running would have moved on to 1 cluster by now
    await expect(label).toContainText('Join 87 of 89 · 3 clusters left');
    await expect(playground.getByRole('button', { name: 'Play', exact: true })).toHaveCount(1);
  });
});

test.describe('DBSCAN lesson', () => {
  const url = '/topics/unsupervised/dbscan/';

  test('the two half moons are two clusters, and the growth of a cluster can be stepped through', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const label = playground.locator('.playback-label');
    const readout = playground.locator('.playground-readout');
    await expect(label).toHaveText('Step 100 of 100 · Finished: 2 clusters, 0 noise points.');
    await expect(readout).toContainText('2 clusters · points in them: 50, 50 · 0 noise points');
    await expect(readout).toContainText('99 core points · 1 border point (with a ring)');
    await expect(readout).toContainText('Inside the circle around the diamond: 2 points. A point at that place would not be a core point.');

    await playground.getByRole('button', { name: 'First', exact: true }).click();
    await expect(label).toHaveText('Step 0 of 100 · No point has a cluster yet.');
    await playground.getByRole('button', { name: 'Next', exact: true }).click();
    await expect(label).toHaveText('Step 1 of 100 · A new cluster starts at a core point (cluster 1).');
    await playground.getByRole('button', { name: 'Next', exact: true }).click();
    await expect(label).toHaveText('Step 2 of 100 · A point within the radius of a core point joins cluster 1.');
  });

  test('the radius at both ends: pieces and noise when it is small, one cluster when it is big', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const readout = playground.locator('.playground-readout');
    await playground.locator('#eps-slider-input').fill('0.7');
    await expect(readout).toContainText('5 clusters · points in them: 39, 37, 6, 7, 5 · 6 noise points');
    await playground.locator('#eps-slider-input').fill('0.1');
    await expect(readout).toContainText('0 clusters · 100 noise points');
    await expect(playground.locator('.playground-message')).toContainText('everything is noise');
    await playground.locator('#eps-slider-input').fill('3');
    await expect(readout).toContainText('1 cluster · points in them: 100 · 0 noise points');
    await playground.locator('#min-points-slider-input').fill('15');
    await playground.locator('#min-points-slider-input').fill('1');
    await expect(playground).not.toContainText('NaN');
  });

  test('strange points become noise; Reset brings the moons back', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const readout = playground.locator('.playground-readout');
    await playground.locator('#eps-slider-input').fill('1');
    await playground.getByLabel('Data', { exact: true }).selectOption('withOutliers');
    await expect(readout).toContainText('2 clusters · points in them: 36, 36 · 8 noise points');
    await playground.getByRole('button', { name: 'Reset', exact: true }).click();
    await expect(readout).toContainText('2 clusters · points in them: 50, 50 · 0 noise points');
    await expect(playground.locator('.playground-message[role="status"]')).toBeHidden();
  });
});

test.describe('Gaussian mixtures lesson', () => {
  const url = '/topics/unsupervised/gaussian-mixtures/';

  test('two long groups get one bell each, a place between them is shared, and the steps can be played back', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const label = playground.locator('.playback-label');
    const readout = playground.locator('.playground-readout');
    await expect(label).toHaveText('Step 108 of 108 · Finished: another round would change almost nothing.');
    await expect(readout).toContainText('Shares of the bells: blue bell 50% · orange bell 50%');
    await expect(readout).toContainText('The diamond belongs to: blue bell 52% · orange bell 48%');
    await expect(readout).toContainText('Points with a ring (no bell above 90%): 0');
    await expect(readout).toContainText(/log-likelihood: [−-]3\.27/);

    await playground.getByRole('button', { name: 'First', exact: true }).click();
    await expect(label).toHaveText('Step 0 of 108 · Start: round bells on points of the data, with equal shares.');
    await playground.getByRole('button', { name: 'Next', exact: true }).click();
    await expect(label).toHaveText('Step 1 of 108 · E step: every point is shared out between the bells.');
    await expect(readout).toContainText('Points with a ring (no bell above 90%): 19');
    await playground.getByRole('button', { name: 'Next', exact: true }).click();
    await expect(label).toHaveText('Step 2 of 108 · M step: every bell is fitted to its share of the points.');
  });

  test('other numbers of bells, the k-means tint and hard shapes work; Reset restores everything', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const readout = playground.locator('.playground-readout');
    const tint = playground.getByLabel('Pale colours show', { exact: true });
    await playground.locator('#bells-slider-input').fill('1');
    await expect(readout).toContainText('Shares of the bells: blue bell 100%');
    await playground.locator('#bells-slider-input').fill('3');
    await expect(readout).toContainText('Points with a ring (no bell above 90%): 22');
    await tint.selectOption('kmeans');
    await tint.selectOption('none');
    await playground.locator('#bells-slider-input').fill('5');
    await playground.getByLabel('Data', { exact: true }).selectOption('rings');
    await expect(playground.locator('.playback-label')).toContainText('Finished');
    await playground.locator('#bells-slider-input').fill('2'); // two bells cannot describe a ring: the run uses all its rounds
    await expect(playground.locator('.playback-label')).toContainText('Stopped after 100 rounds.');
    await playground.getByRole('button', { name: 'New random start' }).click();
    await expect(playground).not.toContainText('NaN');

    await playground.getByRole('button', { name: 'Reset', exact: true }).click();
    await expect(readout).toContainText('Shares of the bells: blue bell 50% · orange bell 50%');
    await expect(tint).toHaveValue('mixture');
    await expect(playground.locator('.surface3d')).toHaveCount(1);
  });
});

test.describe('PCA lesson', () => {
  const url = '/topics/unsupervised/pca/';

  test('turning the line changes the share of the spread that is kept; the button finds the best direction', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const readout = playground.locator('.playground-readout');
    await expect(readout).toContainText('The line at 0° keeps 60.5% of the spread (5.81 of 9.6) and loses 3.79.');
    await expect(readout).toContainText('The best direction is 38.6°. It keeps 97.5%.');

    await playground.locator('#angle-slider-input').fill('129');
    await expect(readout).toContainText('The line at 129° keeps 2.5% of the spread');
    await playground.getByRole('button', { name: 'Turn the line to the best direction' }).click();
    await expect(readout).toContainText('The line at 39° keeps 97.5% of the spread');
  });

  test('round data has no good single direction; Reset brings the level line and the first data back', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const readout = playground.locator('.playground-readout');
    await playground.getByLabel('Data', { exact: true }).selectOption('blobs');
    await expect(readout).toContainText('It keeps 52.0%.');
    await playground.locator('#angle-slider-input').fill('180');
    await playground.getByLabel('Data', { exact: true }).selectOption('rings');
    await expect(playground).not.toContainText('NaN');
    await playground.getByRole('button', { name: 'Reset', exact: true }).click();
    await expect(readout).toContainText('The line at 0° keeps 60.5% of the spread');
  });

  test('three inputs kept as one, two or three numbers', async ({ page }) => {
    const playground = await openPlayground(page, url, 1);
    const readout = playground.locator('.playground-readout');
    await expect(readout).toContainText('2 of 3 directions kept: 99.1% of the spread');
    await expect(readout).toContainText('Mean squared distance between a point and its rebuilt copy: 0.0447');
    await playground.locator('#kept-slider-input').fill('1');
    await expect(readout).toContainText('1 of 3 directions kept: 79.9% of the spread');
    await expect(readout).toContainText('rebuilt copy: 0.974');
    await playground.locator('#kept-slider-input').fill('3');
    await expect(readout).toContainText('3 of 3 directions kept: 100.0% of the spread');
    await expect(playground).not.toContainText('NaN');
  });
});

test.describe('anomaly detection lesson', () => {
  const url = '/topics/unsupervised/anomaly-detection/';

  test('one bell flags the points far from the mean and finds seven of the eight planted points', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const readout = playground.locator('.playground-readout');
    await expect(readout).toContainText('8 of 80 points flagged (score 1.71 or more)');
    await expect(readout).toContainText('Of the 8 planted strange points, 7 are flagged.');
    await expect(readout).toContainText('Score at the diamond: 0.144 spreads from the mean');

    await playground.locator('#share-slider-input').fill('0.05');
    await expect(readout).toContainText('4 of 80 points flagged');
    await expect(readout).toContainText('Of the 8 planted strange points, 4 are flagged.');
    await playground.locator('#share-slider-input').fill('0');
    await expect(readout).toContainText('0 of 80 points flagged');
    await playground.locator('#share-slider-input').fill('0.3');
    await expect(readout).toContainText('24 of 80 points flagged');
  });

  test('the isolation forest shows the cuts of one tree around the diamond; other trees and new trees can be asked for', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const readout = playground.locator('.playground-readout');
    await expect(playground.getByRole('button', { name: 'Another tree' })).toHaveCount(0); // only for the forest
    await playground.getByLabel('Method', { exact: true }).selectOption('isolation');
    await expect(readout).toContainText('Of the 8 planted strange points, 7 are flagged.');
    await expect(readout).toContainText('Score at the diamond: 0.485 (near 1 = strange, below 0.5 = normal)');
    await expect(readout).toContainText('In tree 1 the cuts stop after 6, the limit of a tree.');
    await expect(readout).toContainText(/points are still in the box around the diamond, so this tree counts as [0-9.]+ cuts\. Over all 100 trees: 7\.8 cuts on average\. A usual point needs about 7\.47\./);

    await playground.getByRole('button', { name: 'Another tree' }).click();
    await expect(readout).toContainText('In tree 2 the diamond is alone after 5 cuts. Over all 100 trees: 7.8 cuts on average.');
    await playground.getByRole('button', { name: 'New random trees' }).click();
    await expect(readout).toContainText(/In tree 1 (the diamond is alone after|the cuts stop after)/);
  });

  test('other data works without broken numbers; Reset brings back the first method and data', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const readout = playground.locator('.playground-readout');
    await playground.getByLabel('Data', { exact: true }).selectOption('moons');
    await expect(readout).toContainText('10 of 100 points flagged');
    await expect(readout).not.toContainText('planted');
    await playground.getByLabel('Method', { exact: true }).selectOption('isolation');
    await playground.getByLabel('Data', { exact: true }).selectOption('rings');
    await expect(playground).not.toContainText('NaN');
    await playground.getByRole('button', { name: 'Reset', exact: true }).click();
    await expect(readout).toContainText('8 of 80 points flagged (score 1.71 or more)');
    await expect(playground.getByLabel('Method', { exact: true })).toHaveValue('spreads');
  });

  test('anomaly detection: a file whose columns are exactly related flags no point', async ({ page }) => {
    const playground = await openPlayground(page, `${base}anomaly-detection/`);
    await playground.getByLabel('Data', { exact: true }).selectOption('csv');
    const related = ['celsius,fahrenheit', ...Array.from({ length: 30 }, (_, i) => `${i},${32 + 1.8 * i}`)].join('\n');
    await playground.locator('input[type="file"]').setInputFiles({ name: 'degrees.csv', mimeType: 'text/csv', buffer: Buffer.from(related) });
    await expect(playground.locator('.playground-message')).toContainText('no point can be called strange');
    await expect(playground.locator('.playground-readout')).toContainText('0 of 30 points flagged');
  });
});

test.describe('t-SNE and UMAP lesson', () => {
  const url = '/topics/unsupervised/tsne-umap/';

  test('the picture keeps more neighbours than PCA, and its forming can be played back', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const label = playground.locator('.playback-label');
    const readout = playground.locator('.playground-readout');
    await expect(label).toHaveText('Iteration 500 of 500 · Finished. Points that were close in the data lie close in the picture.');
    // t-SNE amplifies tiny rounding differences between JavaScript engines, so its score is checked as a range
    await expect(readout).toContainText(/Neighbour score of this picture: 0\.9[89] /);
    await expect(readout).toContainText('Neighbour score of the PCA picture below: 0.91 (its two directions hold 41.5% of the spread)');

    await playground.getByRole('button', { name: 'First', exact: true }).click();
    await expect(label).toHaveText('Iteration 0 of 500 · The start: all the points lie in one tiny random dot.');
    await playground.getByRole('button', { name: 'Next', exact: true }).click();
    await expect(label).toHaveText('Iteration 10 of 500 · First phase: neighbours pull each other strongly, so that groups form.');
  });

  test('the perplexity, a new start and the other data change the picture; Reset brings the digits back', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const readout = playground.locator('.playground-readout');
    await playground.locator('#perplexity-slider-input').fill('2');
    await expect(readout).toContainText(/Neighbour score of this picture: 0\.(8[89]|9[0-6]) /);
    await playground.locator('#perplexity-slider-input').fill('45');
    await expect(readout).toContainText(/Neighbour score of this picture: 0\.9[89] /);
    await playground.getByRole('button', { name: 'New random start' }).click();
    await expect(playground).not.toContainText('NaN');

    await playground.getByRole('button', { name: 'Reset', exact: true }).click();
    await playground.getByLabel('Data', { exact: true }).selectOption('groups8');
    await expect(readout).toContainText(/Neighbour score of this picture: 0\.9[5-8] /);
    await expect(readout).toContainText('PCA picture below: 0.92 (its two directions hold 90.9% of the spread)');
    await playground.getByRole('button', { name: 'Reset', exact: true }).click();
    await expect(readout).toContainText(/Neighbour score of this picture: 0\.9[89] /);
    await expect(playground.getByLabel('Data', { exact: true })).toHaveValue('digits');
  });

  test('the UMAP code is shown without an output, and the page says that it was not run', async ({ page }) => {
    await page.goto(url);
    const block = page.locator('.code-block', { hasText: 'umap_example.py' });
    await expect(block).toHaveCount(1);
    await expect(block.locator('.code-output')).toHaveCount(0);
    await expect(page.locator('main')).toContainText('This example was not run for this page');
  });
});

test.describe('six unsupervised lessons with a data row', () => {
  for (const slug of ['k-means', 'hierarchical-clustering', 'dbscan', 'gaussian-mixtures', 'pca', 'anomaly-detection']) {
    test(`${slug}: a file with two columns of numbers is used and stretched; Reset puts the data row back`, async ({ page }) => {
      const playground = await openPlayground(page, `${base}${slug}/`);
      const data = playground.getByLabel('Data', { exact: true });
      const builtIn = await data.inputValue();
      await data.selectOption('csv');
      await playground.locator('input[type="file"]').setInputFiles({ name: 'people.csv', mimeType: 'text/csv', buffer: Buffer.from(twoColumns) });
      await expect(playground.getByLabel('First input', { exact: true })).toHaveValue('height');
      await expect(playground.getByLabel('Second input', { exact: true })).toHaveValue('weight');
      await expect(playground.locator('.playground-note').filter({ hasText: 'stretched to the same range, 1 to 9' })).toHaveCount(1);
      await expect(playground).not.toContainText('NaN');

      await playground.getByRole('button', { name: 'Reset', exact: true }).click();
      await expect(data).toHaveValue(builtIn);
      await expect(playground.locator('.csv-upload')).toHaveCount(0);
      await expect(playground.locator('input[type="file"]')).toHaveCount(0);
      await expect(playground.locator('.playground-note').filter({ hasText: 'stretched to the same range' })).toHaveCount(0);
    });
  }
});
