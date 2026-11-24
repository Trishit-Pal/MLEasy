import { expect, test } from '@playwright/test';
import { openPlayground } from './helpers';

// The lessons of the Core ideas section.
test.describe('overfitting and underfitting lesson', () => {
  const url = '/topics/core/overfitting-underfitting/';

  test('the degree slider moves from "too simple" to "about right" to "too flexible"', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const readout = playground.locator('.playground-readout');
    await expect(readout).toContainText('Degree 1 · training loss = 37.4 · test loss = 58.6');
    await expect(readout).toContainText('Too simple (underfitting)');

    await playground.locator('#degree-slider-input').fill('5');
    await expect(readout).toContainText('test loss = 9.74');
    await expect(readout).toContainText('About right');

    await playground.locator('#degree-slider-input').fill('9');
    await expect(readout).toContainText('training loss = 1.95 · test loss = 1120');
    await expect(readout).toContainText('Too flexible (overfitting)');
  });

  test('a degree too high for the number of points is cut down and the page says so (Review Focus 3)', async ({ page }) => {
    const playground = await openPlayground(page, url);
    await playground.locator('#train-slider-input').fill('5');
    await playground.locator('#degree-slider-input').fill('12');
    await expect(playground.locator('.playground-message')).toHaveText(
      'With 5 training points the degree cannot be higher than 4, so degree 4 is used.',
    );
    await expect(playground.locator('.playground-readout')).toContainText('Degree 4 · training loss = 0.000');
    await expect(playground).not.toContainText('NaN');
  });
});

test.describe('train/test split lesson', () => {
  const url = '/topics/core/train-test-split/';

  test('one split shows the two losses, and shuffling changes the test loss', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const readout = playground.locator('.playground-readout');
    await expect(readout).toContainText('21 points for training, 9 for testing · training loss = 12.6 · test loss = 18.7');
    await playground.getByRole('button', { name: 'Shuffle again' }).click();
    await expect(readout).toContainText('test loss = 19.6');
  });

  test('the smallest share still leaves test points and a fitted line (Review Focus 4)', async ({ page }) => {
    const playground = await openPlayground(page, url);
    await playground.locator('#share-slider-input').fill('0.1');
    await expect(playground.locator('.playground-readout')).toContainText('27 points for training, 3 for testing');
    await expect(playground.locator('.plot-line--model').first()).toBeVisible();
    await expect(playground).not.toContainText('NaN');
  });

  test('k folds shows every fold and their average, and a fold can be picked', async ({ page }) => {
    const playground = await openPlayground(page, url);
    await playground.getByLabel('Method', { exact: true }).selectOption('kfold');
    const readout = playground.locator('.playground-readout');
    await expect(playground.locator('.fold-strip button')).toHaveCount(5);
    await expect(readout).toContainText('Average test loss of all 5 folds = 14.9');
    await expect(readout).toContainText('Fold 1 of 5 is the test fold');

    await playground.locator('.fold-strip button').nth(2).click();
    await expect(readout).toContainText('Fold 3 of 5 is the test fold');
    await expect(readout).toContainText('test loss = 20.7');
    await expect(readout).toContainText('Average test loss of all 5 folds = 14.9');
  });
});

test.describe('metrics lesson', () => {
  const url = '/topics/core/metrics/';

  test('the regression part shows the four metrics and "use the best line" improves them', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const values = playground.locator('.metric-value');
    await expect(values).toHaveText(['4.9', '32.1', '5.67', '0.776']);
    await playground.getByRole('button', { name: 'Use the best line' }).click();
    await expect(values).toHaveText(['3.06', '14', '3.75', '0.902']);
  });

  test('the threshold changes the confusion matrix and the metrics', async ({ page }) => {
    await page.goto(url);
    const playground = page.locator('.playground').nth(1);
    await playground.scrollIntoViewIfNeeded();
    await page.waitForSelector('astro-island[component-export="ClassificationMetricsPlayground"]:not([ssr])');
    const counts = playground.locator('.confusion-table strong');
    const values = playground.locator('.metric-value');
    await expect(counts).toHaveText(['15', '5', '2', '18']);
    await expect(values).toHaveText(['0.825', '0.882', '0.75', '0.811']);

    await playground.locator('#threshold-slider-input').fill('0.3');
    await expect(counts).toHaveText(['20', '0', '13', '7']);
    await expect(values.nth(2)).toHaveText('1');
  });

  test('a threshold that calls nothing "yes" shows a dash and says why, never NaN (Review Focus 5)', async ({ page }) => {
    await page.goto(url);
    const playground = page.locator('.playground').nth(1);
    await playground.scrollIntoViewIfNeeded();
    await page.waitForSelector('astro-island[component-export="ClassificationMetricsPlayground"]:not([ssr])');
    await playground.locator('#threshold-slider-input').fill('1');
    const values = playground.locator('.metric-value');
    await expect(values).toHaveText(['0.5', '—', '0', '—']);
    await expect(playground).toContainText('Nothing is called "yes" at this threshold, so precision cannot be worked out.');
    await expect(playground).not.toContainText('NaN');
  });
});

test.describe('feature scaling lesson', () => {
  const url = '/topics/core/feature-scaling/';

  test('without scaling gradient descent is stuck; with standard scaling it arrives', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const tiles = playground.locator('.metric-value');
    await expect(tiles.nth(1)).toHaveText('0.0000000012');
    await expect(tiles.nth(2)).toHaveText('202,223');
    await expect(playground.locator('.metric-tile').nth(2)).toContainText('best possible: 97,072. Not arrived.');

    await playground.getByLabel('Scaling', { exact: true }).selectOption('standard');
    await expect(tiles.nth(1)).toHaveText('0.28');
    await expect(tiles.nth(2)).toHaveText('97,072');
    await expect(playground.locator('.metric-tile').nth(2)).toContainText('Arrived.');
    await expect(playground).not.toContainText('NaN');
    await expect(playground).not.toContainText(/d[eE][-+]d/); // no number in "e" notation
  });
});

test.describe('hyperparameter tuning lesson', () => {
  const url = '/topics/core/hyperparameter-tuning/';

  test('grid and random search use the same number of tries, and the budget slider changes it', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const tiles = playground.locator('.metric-tile');
    await expect(tiles.nth(0)).toContainText('Grid search: best of 9 tries');
    await expect(tiles.nth(0)).toContainText('validation loss 10.8');
    await expect(tiles.nth(1)).toContainText('Random search: best of 9 tries');
    await expect(tiles.nth(1)).toContainText('validation loss 9.29');
    await expect(playground.locator('.plot2d-box .plot-point')).toHaveCount(18);

    await playground.locator('#budget-slider-input').fill('2');
    await expect(tiles.nth(0)).toContainText('best of 4 tries');
    await expect(tiles.nth(0)).toContainText('validation loss 56.1');
    await expect(playground.locator('.plot2d-box .plot-point')).toHaveCount(8);
  });

  test('"new random tries" changes the random result only', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const tiles = playground.locator('.metric-tile');
    const gridBefore = await tiles.nth(0).innerText();
    const randomBefore = await tiles.nth(1).innerText();
    await playground.getByRole('button', { name: 'New random tries' }).click();
    await expect(tiles.nth(1)).not.toHaveText(randomBefore);
    expect(await tiles.nth(0).innerText()).toBe(gridBefore);
  });
});
