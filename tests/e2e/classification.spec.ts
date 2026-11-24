import { expect, test } from '@playwright/test';
import { clickInGraph, openPlayground } from './helpers';

// The lessons of the Classification section.
test.describe('logistic regression lesson', () => {
  const url = '/topics/classification/logistic-regression/';

  test('the S-curve: the best values give the smallest loss, and the threshold changes who is called "pass"', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const readout = playground.locator('.playground-readout');
    await expect(readout).toContainText('Loss: 0.351 (the best possible: 0.122)');
    await expect(readout).toContainText('Right for 20 of 24 students');

    await playground.getByRole('button', { name: 'Use the best values' }).click();
    await expect(readout).toContainText('Loss: 0.122 (the best possible: 0.122)');
    await expect(readout).toContainText('Right for 23 of 24 students');

    await playground.locator('#threshold-slider-input').fill('0.95');
    await expect(readout).toContainText('Called "pass": 11 students (11 right, 0 wrong) · called "fail": 13 students (10 right, 3 wrong)');
  });

  test('two inputs: training can be played back, and the model gives a chance for the new point', async ({ page }) => {
    const playground = await openPlayground(page, url, 1);
    const label = playground.locator('.playback-label');
    await expect(label).toHaveText('Step 100 of 100 · loss = 0.142 · right for 95% of the points');
    await expect(playground.locator('canvas.plot-heat')).toBeVisible();
    await expect(playground.locator('.playground-readout')).toContainText('chance of group B (orange squares) = 56%');

    await playground.getByRole('button', { name: 'First', exact: true }).click();
    await expect(label).toHaveText('Step 0 of 100 · loss = 0.693 · right for 50% of the points');
    await expect(playground.locator('canvas.plot-heat')).toHaveCount(0); // no regions before the first step
  });

  test('the data row: another dataset, a clicked point of the chosen group, and the explanation for separable groups', async ({ page }) => {
    const playground = await openPlayground(page, url, 1);
    await playground.getByLabel('Data', { exact: true }).selectOption('blobs');
    await expect(playground.locator('.playground-message')).toContainText('A straight line separates the two groups perfectly');
    await expect(playground.locator('.playback-label')).toContainText('right for 100% of the points');

    const dots = playground.locator('.plot2d-box').first().locator('.plot-point');
    const before = await dots.count();
    await playground.getByLabel('A click adds a point to', { exact: true }).selectOption('1');
    await clickInGraph(page, playground, 0.08, 0.92); // bottom left: deep inside the area of group A
    await expect(dots).toHaveCount(before + 1);
    await expect(playground.locator('.playground-message[role="status"]')).toBeHidden(); // the groups are no longer separable
    await expect(playground).not.toContainText('NaN');
  });

  test('my own file: two input columns and a group column; three groups get an explanation; a file with one group is refused', async ({ page }) => {
    const playground = await openPlayground(page, url, 1);
    await playground.getByLabel('Data', { exact: true }).selectOption('csv');
    const file = playground.locator('input[type="file"]');

    const pets = 'weight,height,kind\n4,25,cat\n5,28,cat\n30,60,dog\n28,55,dog\n35,65,dog\n1,10,bird\n2,12,bird\n6,30,cat\n';
    await file.setInputFiles({ name: 'pets.csv', mimeType: 'text/csv', buffer: Buffer.from(pets) });
    await expect(playground.getByLabel('First input', { exact: true })).toHaveValue('weight');
    await expect(playground.getByLabel('Second input', { exact: true })).toHaveValue('height');
    await expect(playground.getByLabel('Group', { exact: true })).toHaveValue('kind');
    await expect(playground.locator('.playground-message')).toContainText('This file has 3 groups');
    await expect(playground.locator('.playground-message')).toContainText('"dog"');
    await expect(playground.locator('.plot2d-box').first().locator('.plot-point')).toHaveCount(8 + 1);
    await expect(playground.getByLabel('A click adds a point to', { exact: true }).locator('option')).toHaveCount(3);

    const oneGroup = 'a,b,kind\n1,2,cat\n3,4,cat\n5,6,cat\n';
    await file.setInputFiles({ name: 'one.csv', mimeType: 'text/csv', buffer: Buffer.from(oneGroup) });
    await expect(playground.locator('.csv-error')).toContainText('at least two different groups');
    await expect(playground.locator('.plot2d-box').first().locator('.plot-point')).toHaveCount(60 + 1); // back to the built-in data
    await expect(playground).not.toContainText('NaN');
  });
});

test.describe('softmax regression lesson', () => {
  const url = '/topics/classification/softmax-regression/';

  test('from scores to chances: the worked example, and only the differences between the scores count', async ({ page }) => {
    await page.goto(url);
    const playground = page.locator('.playground').first();
    await playground.scrollIntoViewIfNeeded();
    await playground.locator('xpath=ancestor::astro-island[not(@ssr)]').waitFor();
    const rows = playground.locator('tbody tr');
    await expect(rows.nth(0)).toContainText('66.5%');
    await expect(rows.nth(1)).toContainText('24.5%');
    await expect(rows.nth(2)).toContainText('9.0%');
    await expect(rows.nth(0)).toContainText('group A (highest)');

    await playground.locator('#score-slider-0-input').fill('3');
    await playground.locator('#score-slider-1-input').fill('2');
    await playground.locator('#score-slider-2-input').fill('1');
    await expect(rows.nth(0)).toContainText('66.5%');
    await expect(rows.nth(2)).toContainText('9.0%');

    await playground.locator('#score-slider-2-input').fill('5');
    await expect(rows.nth(2)).toContainText('group C (highest)');
    await expect(playground).not.toContainText('NaN');
  });

  test('three groups: the model gives a chance for every group, and training can be played back', async ({ page }) => {
    const playground = await openPlayground(page, url, 1);
    const label = playground.locator('.playback-label');
    await expect(label).toHaveText('Step 100 of 100 · loss = 0.123 · right for 95% of the points');
    await expect(playground.locator('.playground-readout')).toContainText(
      'group A (blue circles) 4% · group B (orange squares) 15% · group C (green triangles) 81%',
    );
    await expect(playground.locator('.playground-readout')).toContainText('The model puts it in group C (green triangles).');

    await playground.getByRole('button', { name: 'First', exact: true }).click();
    await expect(label).toHaveText('Step 0 of 100 · loss = 1.1 · right for 33% of the points');
    await expect(playground.locator('.playground-readout')).toContainText('group A (blue circles) 33% · group B (orange squares) 33% · group C (green triangles) 33%');
  });

  test('with data of two groups the model has two groups, and a click adds a point of the chosen group', async ({ page }) => {
    const playground = await openPlayground(page, url, 1);
    await expect(playground.getByLabel('A click adds a point to', { exact: true }).locator('option')).toHaveCount(3);
    await playground.getByLabel('Data', { exact: true }).selectOption('overlap');
    await expect(playground.getByLabel('A click adds a point to', { exact: true }).locator('option')).toHaveCount(2);
    await expect(playground.locator('.playground-readout')).not.toContainText('group C');

    const dots = playground.locator('.plot2d-box').first().locator('.plot-point');
    const before = await dots.count();
    await clickInGraph(page, playground, 0.3, 0.2); // away from the grey cross in the middle, which would be dragged instead
    await expect(dots).toHaveCount(before + 1);
    await expect(playground).not.toContainText('NaN');
  });
});

test.describe('k-nearest neighbours lesson', () => {
  const url = '/topics/classification/k-nearest-neighbours/';

  test('the new point shows the votes of its neighbours, and k changes them', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const readout = playground.locator('.playground-readout');
    await expect(readout).toContainText('The 5 nearest neighbours vote: group A (blue circles) 2 · group B (orange squares) 3');
    await expect(readout).toContainText('The new point is put in group B (orange squares).');
    await expect(readout).toContainText('Right for 97% of the data points.');
    await expect(playground.locator('canvas.plot-heat')).toBeVisible();

    await playground.locator('#k-slider-input').fill('1');
    await expect(readout).toContainText('The 1 nearest neighbour votes: group A (blue circles) 1 · group B (orange squares) 0');
    await expect(readout).toContainText('Right for 100% of the data points.');

    await playground.locator('#k-slider-input').fill('25');
    await expect(readout).toContainText('group A (blue circles) 13 · group B (orange squares) 12');
    await expect(readout).toContainText('Right for 85% of the data points.');
  });

  test('the kind of distance, weighted votes and three groups all work without broken numbers', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const readout = playground.locator('.playground-readout');
    await playground.getByLabel('Closer neighbours count more').check();
    await expect(readout).not.toContainText('group A (blue circles) 2 · group B (orange squares) 3'); // votes are now sums of 1 ÷ distance
    await playground.getByLabel('Distance', { exact: true }).selectOption('manhattan');
    await expect(playground).not.toContainText('NaN');

    await playground.getByLabel('Data', { exact: true }).selectOption('three');
    await expect(readout).toContainText('group C (green triangles)');
    await expect(playground).not.toContainText('NaN');
    await expect(playground).not.toContainText('Infinity');
  });

  test('a clicked point joins the data, and the new point can be asked again', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const dots = playground.locator('.plot2d-box').first().locator('.plot-point');
    const before = await dots.count();
    await clickInGraph(page, playground, 0.15, 0.15);
    await expect(dots).toHaveCount(before + 1);
    await expect(playground.locator('.playground-readout')).toContainText('nearest neighbours vote');
  });
});

test.describe('naive Bayes lesson', () => {
  const url = '/topics/classification/naive-bayes/';

  test('the two tables show what was learned and the calculation for the new point', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const learned = playground.locator('table').nth(0).locator('tbody tr');
    const calculation = playground.locator('table').nth(1).locator('tbody tr');
    await expect(learned).toHaveCount(2);
    await expect(learned.nth(0)).toContainText('3, 1.29');
    await expect(learned.nth(0)).toContainText('4.24, 1.48');
    await expect(calculation.nth(0)).toContainText('0.0927');
    await expect(calculation.nth(0)).toContainText('40%');
    await expect(calculation.nth(1)).toContainText('0.0162');
    await expect(calculation.nth(1)).toContainText('60%');
    const readout = playground.locator('.playground-readout');
    await expect(readout).toContainText('The new point is put in group B (orange squares).');
    await expect(readout).toContainText('The model is right for 95% of the data points.');
  });

  test('a ring is solved, four corners are not, and three groups give three rows', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const readout = playground.locator('.playground-readout');
    const data = playground.getByLabel('Data', { exact: true });
    await data.selectOption('circles');
    await expect(readout).toContainText('right for 100% of the data points');
    await data.selectOption('xor');
    await expect(readout).toContainText('right for 58% of the data points');
    await data.selectOption('three');
    await expect(playground.locator('table').nth(1).locator('tbody tr')).toHaveCount(3);
    await expect(playground).not.toContainText('NaN');
    await expect(playground).not.toContainText('e-');
  });

  test('a clicked point changes what the model learned', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const firstRow = playground.locator('table').nth(0).locator('tbody tr').nth(0);
    await expect(firstRow).toContainText('3, 1.29');
    await clickInGraph(page, playground, 0.9, 0.1); // far from group A: its centre and spread must change
    await expect(firstRow).not.toContainText('3, 1.29');
    await expect(playground.locator('.plot2d-box').first().locator('.plot-point')).toHaveCount(60 + 1 + 1);
  });
});

test.describe('support vector machines lesson', () => {
  const url = '/topics/classification/support-vector-machines/';

  test('the street: support vectors carry a ring, and C makes the street wider or narrower', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const readout = playground.locator('.playground-readout');
    await expect(readout).toContainText('Support vectors: 13 of 60 points · width of the street: 1.37');
    await expect(readout).toContainText('Right for 95% of the points.');
    await expect(playground.locator('.plot-ring')).toHaveCount(13);

    await playground.locator('#c-slider-input').fill('-2');
    await expect(readout).toContainText('Support vectors: 38 of 60 points · width of the street: 4.72');
    await expect(playground.locator('.plot-ring')).toHaveCount(38);

    await playground.locator('#c-slider-input').fill('2');
    await expect(readout).toContainText('Support vectors: 10 of 60 points · width of the street: 0.797');
  });

  test('a ring needs the curved border; gamma appears only for it', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const readout = playground.locator('.playground-readout');
    await playground.getByLabel('Data', { exact: true }).selectOption('circles');
    await expect(readout).toContainText('Right for 53% of the points.');
    await expect(playground.locator('#gamma-slider-input')).toHaveCount(0);

    await playground.getByLabel('Kind of border', { exact: true }).selectOption('rbf');
    await expect(readout).toContainText('Support vectors: 48 of 60 points');
    await expect(readout).toContainText('Right for 100% of the points.');
    await expect(readout).not.toContainText('width of the street');

    await playground.locator('#gamma-slider-input').fill('1');
    await expect(readout).toContainText('Support vectors: 59 of 60 points');
    await expect(playground).not.toContainText('NaN');
  });

  test('four corners with a straight border: the page says that the street is wider than the graph', async ({ page }) => {
    const playground = await openPlayground(page, url);
    await playground.getByLabel('Data', { exact: true }).selectOption('xor');
    await expect(playground.locator('.playground-readout')).toContainText('The street is wider than the whole graph');
    await expect(playground.locator('.playground-readout')).not.toContainText('width of the street:');
  });

  test('the lifting picture: a plane between the groups sorts every point right', async ({ page }) => {
    const playground = await openPlayground(page, url, 1);
    const readout = playground.locator('.playground-readout');
    await expect(readout).toContainText('Points on the right side of the plane: 50%');
    await playground.locator('#height-slider-input').fill('7.5');
    await expect(readout).toContainText('Points on the right side of the plane: 100%');
    await expect(readout).toContainText('a circle with a radius of 2.74');
  });
});

test.describe('every classification lesson with a data row', () => {
  const pets = 'weight,height,kind\n4,25,cat\n5,28,cat\n30,60,dog\n28,55,dog\n35,65,dog\n6,30,cat\n';

  for (const [name, url, index] of [
    ['logistic regression', '/topics/classification/logistic-regression/', 1],
    ['softmax regression', '/topics/classification/softmax-regression/', 1],
    ['k-nearest neighbours', '/topics/classification/k-nearest-neighbours/', 0],
    ['naive Bayes', '/topics/classification/naive-bayes/', 0],
    ['support vector machines', '/topics/classification/support-vector-machines/', 0],
  ] as const) {
    test(`${name}: Reset also puts the data row back, with no file form left on the page`, async ({ page }) => {
      const playground = await openPlayground(page, url, index);
      const data = playground.getByLabel('Data', { exact: true });
      const builtIn = await data.inputValue();
      await data.selectOption('csv');
      await playground.locator('input[type="file"]').setInputFiles({ name: 'pets.csv', mimeType: 'text/csv', buffer: Buffer.from(pets) });
      await expect(playground.getByLabel('Group', { exact: true })).toHaveValue('kind');

      await playground.getByRole('button', { name: 'Reset', exact: true }).click();
      await expect(data).toHaveValue(builtIn);
      await expect(playground.locator('.csv-upload')).toHaveCount(0);
      await expect(playground.locator('input[type="file"]')).toHaveCount(0);
    });
  }
});
