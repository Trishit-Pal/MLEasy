import { expect, test } from '@playwright/test';
import { clickInGraph, openPlayground } from './helpers';

// The lessons of the Regression section (Linear regression has its own spec file).
test.describe('polynomial regression lesson', () => {
  const url = '/topics/regression/polynomial-regression/';

  test('the degree changes the curve, its formula and its loss', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const readout = playground.locator('.playground-readout');
    await expect(readout).toContainText('y = 3 + 0.214·x + 0.0058·x²');
    await expect(readout).toContainText('Loss of the curve: 11.8 · loss of a straight line: 34');
    await expect(readout).toContainText('For the new input 70, the curve predicts 46.6.');

    await playground.locator('#degree-slider-input').fill('1');
    await expect(readout).toContainText('y = −11.9 + 0.903·x');
    await expect(readout).toContainText('the curve predicts 51.3.');
  });

  test('a very flexible curve gives a wild answer outside the data, and the page says the input is outside', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const readout = playground.locator('.playground-readout');
    await playground.locator('#input-slider-input').fill('130');
    await expect(readout).toContainText('the curve predicts 130. This input lies outside the data');
    await playground.locator('#degree-slider-input').fill('10');
    await expect(readout).toContainText('the curve predicts -3300.');
    await expect(playground).not.toContainText('NaN');
    await expect(playground).not.toContainText('e+');
  });

  test('my own points: three clicks and degree 5 give a degree 2 curve, and the page says why', async ({ page }) => {
    const playground = await openPlayground(page, url);
    await playground.getByLabel('Data', { exact: true }).selectOption('own');
    await expect(playground.locator('.playground-message')).toContainText('Click on the graph to add points');
    await playground.locator('#degree-slider-input').fill('5');
    const dots = playground.locator('.plot2d-box .plot-point');
    const places = [[0.2, 0.7], [0.5, 0.3], [0.8, 0.6]];
    for (let i = 0; i < places.length; i++) {
      await clickInGraph(page, playground, places[i][0], places[i][1]);
      await expect(dots).toHaveCount(i + 2); // the clicked points so far, and the diamond of the prediction
    }
    await expect(playground.locator('.playground-message')).toHaveText('With 3 different x values the degree cannot be higher than 2, so degree 2 is used.');
    await expect(playground.locator('.plot2d-box .plot-point')).toHaveCount(3 + 1);
  });

  test('polynomial regression: a file with repeated x values stays sane at degree 10', async ({ page }) => {
    const playground = await openPlayground(page, '/topics/regression/polynomial-regression/');
    await playground.getByLabel('Data', { exact: true }).selectOption('csv');
    const rows = ['hours,score', ...[1, 2, 3, 4, 5].flatMap((x) => [0, 1, 2, 3].map((k) => `${x},${40 + 8 * x + k}`))].join('\n');
    await playground.locator('input[type="file"]').setInputFiles({ name: 'hours.csv', mimeType: 'text/csv', buffer: Buffer.from(rows) });
    await playground.locator('#degree-slider-input').fill('10');
    await expect(playground.locator('.playground-message')).toHaveText('With 5 different x values the degree cannot be higher than 4, so degree 4 is used.');
    const readout = await playground.locator('.playground-readout').innerText();
    expect(readout).not.toMatch(/\d{9,}/); // no number with nine or more digits in a row
    expect(readout).not.toContain('NaN');
  });

  test('polynomial regression: the first clicked point gives a flat line, not a sentence about a formula that is too long', async ({ page }) => {
    const playground = await openPlayground(page, '/topics/regression/polynomial-regression/');
    await playground.getByLabel('Data', { exact: true }).selectOption('own');
    await clickInGraph(page, playground, 0.4, 0.4);
    const readout = playground.locator('.playground-readout');
    await expect(readout).toContainText('y = 6');
    await expect(readout).not.toContainText('too long to show');
  });
});

test.describe('ridge, lasso and elastic net lesson', () => {
  const url = '/topics/regression/ridge-lasso/';

  test('a small ridge penalty calms the curve: the test loss falls from 852 to 12', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const readout = playground.locator('.playground-readout');
    await expect(readout).toContainText('Training loss: 2.03 · test loss: 12 (without a penalty: 0.677 and 852)');
    await expect(readout).toContainText('weights that are exactly 0: 0 of 9');

    await playground.getByLabel('Penalty', { exact: true }).selectOption('none');
    await expect(readout).toContainText('Training loss: 0.677 · test loss: 852');
    await expect(playground.locator('#alpha-slider-input')).toBeDisabled();
  });

  test('lasso sets weights to exactly 0, and the strongest penalty leaves a flat line', async ({ page }) => {
    const playground = await openPlayground(page, url);
    await playground.getByLabel('Penalty', { exact: true }).selectOption('lasso');
    await playground.locator('#alpha-slider-input').fill('0');
    await expect(playground.locator('.playground-readout')).toContainText('weights that are exactly 0: 7 of 9');
    await expect(playground.locator('.weight-list .is-zero')).toHaveCount(7);

    await playground.locator('#alpha-slider-input').fill('3');
    await expect(playground.locator('.playground-message')).toContainText('The model is now a flat line');
    await expect(playground).not.toContainText('NaN');
  });

  test('the diamond: lasso reaches a corner where one weight is exactly 0, ridge never does', async ({ page }) => {
    await page.goto(url);
    const playground = page.locator('.playground').nth(1);
    await playground.scrollIntoViewIfNeeded();
    await playground.locator('xpath=ancestor::astro-island[not(@ssr)]').waitFor();
    const readout = playground.locator('.playground-readout');
    await expect(readout).toContainText('w₁ = 1.7, w₂ = 0.3. Neither weight is 0.');
    await playground.locator('#shape-alpha-slider-input').fill('1');
    await expect(readout).toContainText('w₁ = 1, w₂ = 0. One weight is exactly 0.');
    await playground.getByLabel('Penalty', { exact: true }).selectOption('ridge');
    await expect(readout).toContainText('w₁ = 1, w₂ = 0.3. Neither weight is 0.');
  });
});
