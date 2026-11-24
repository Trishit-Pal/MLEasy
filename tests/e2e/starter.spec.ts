import { expect, test, type Locator, type Page } from '@playwright/test';
import { clickInGraph, openPlayground } from './helpers';

// The Starter lessons.
test.describe('slopes, derivatives and gradients lesson', () => {
  const url = '/topics/starter/slopes-derivatives-gradients/';

  test('moving the second point closer brings the slope to the true slope', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const readout = playground.locator('.playground-readout');
    await expect(readout).toContainText('rise ÷ run = 3 ÷ 1 = 3');
    await expect(readout).toContainText('Slope of the curve at the point (the derivative) = 2');

    await playground.locator('#gap-slider-input').fill('0.1');
    await expect(readout).toContainText('= 2.1');
    await playground.locator('#x-slider-input').fill('0');
    await expect(readout).toContainText('The slope is zero: the curve is flat here.');
  });

  test('stepping downhill on the gradient map lowers the height until the ground is flat', async ({ page }) => {
    await page.goto(url);
    const playground = page.locator('.playground').nth(1);
    await playground.scrollIntoViewIfNeeded();
    await page.waitForSelector('astro-island[component-export="GradientPlayground"]:not([ssr])');
    const readout = playground.locator('.playground-readout');
    await expect(readout).toContainText('height = 25');
    await expect(readout).toContainText('Gradient = (-8, 6)');
    await expect(playground.locator('.plot-arrow')).toHaveCount(2);

    const step = playground.getByRole('button', { name: 'Take one step downhill' });
    await step.click();
    await expect(readout).toContainText('height = 16');
    for (let i = 0; i < 60; i++) await step.click();
    await expect(readout).toContainText('The ground is flat here');
    await expect(playground.locator('.plot-arrow')).toHaveCount(0);
    await expect(playground).not.toContainText('NaN');
  });
});

test.describe('vectors and matrices lesson', () => {
  const url = '/topics/starter/vectors-and-matrices/';

  test('shows the sum, the dot product and the angle of the two vectors', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const readout = playground.locator('.playground-readout');
    await expect(readout).toContainText('a = (3, 1), length 3.16');
    await expect(readout).toContainText('a + b = (4, 3.5)');
    await expect(readout).toContainText('a · b = 3 × 1 + 1 × 2.5 = 5.5');
    await expect(readout).toContainText('point roughly the same way');
    await expect(playground.locator('.plot-arrow')).toHaveCount(3);
  });

  test('a matrix moves the shape, and a flat matrix is explained', async ({ page }) => {
    const playground = await openPlayground(page, url);
    await playground.getByLabel('Show', { exact: true }).selectOption('matrix');
    const readout = playground.locator('.playground-readout');
    await playground.getByLabel('Matrix', { exact: true }).selectOption('scale');
    await expect(readout).toContainText('(1, 0) goes to (2, 0)');
    await expect(readout).toContainText('Areas become 4 times as big.');

    await playground.getByLabel('Matrix', { exact: true }).selectOption('squash');
    await expect(readout).toContainText('squashes the whole shape onto one line');

    await playground.locator('#cell-01-slider-input').fill('0.3');
    await expect(playground.getByLabel('Matrix', { exact: true })).toHaveValue('custom');
    await expect(playground).not.toContainText('NaN');
  });
});

test.describe('probability basics lesson', () => {
  const url = '/topics/starter/probability-basics/';

  test('more throws bring the share close to the true chance', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const readout = playground.locator('.playground-readout');
    await expect(readout).toHaveText('53 of 100 throws gave heads. Share = 0.53. True chance = 0.5.');
    await playground.locator('#throws-slider-input').fill('2000');
    await expect(readout).toContainText('1011 of 2000 throws gave heads. Share = 0.505.');
    await playground.getByLabel('Throw', { exact: true }).selectOption('die');
    await expect(readout).toContainText('gave a six');
    await expect(playground.locator('.optimizer-table thead th')).toHaveCount(7);
  });

  test('the bell curve gives 68.3%, 95.4% and 99.7% for one, two and three spreads', async ({ page }) => {
    await page.goto(url);
    const playground = page.locator('.playground').nth(1);
    await playground.scrollIntoViewIfNeeded();
    await page.waitForSelector('astro-island[component-export="BellPlayground"]:not([ssr])');
    const readout = playground.locator('.playground-readout');
    await expect(readout).toContainText('between -1 and 1 = 68.3%');
    await playground.getByRole('button', { name: '2 spreads' }).click();
    await expect(readout).toContainText('95.4%');
    await playground.getByRole('button', { name: '3 spreads' }).click();
    await expect(readout).toContainText('99.7%');

    await playground.locator('#spread-slider-input').fill('0.3');
    await playground.locator('#samples-slider-input').fill('1000');
    await expect(readout).toContainText('of the 1000 random values');
    await expect(playground.locator('.plot-bar').first()).toBeVisible();
    await expect(playground).not.toContainText('NaN');
  });
});

test.describe('NumPy basics lesson', () => {
  const url = '/topics/starter/numpy-basics/';

  /** The array calculator has no 2D graph at its top, so it is opened without the usual scroll-to-graph. */
  async function openCalculator(page: Page): Promise<Locator> {
    await page.goto(url);
    const playground = page.locator('.playground').first();
    await playground.scrollIntoViewIfNeeded();
    await page.waitForSelector('.playground >> xpath=ancestor::astro-island[not(@ssr)]');
    return playground;
  }

  test('shows the NumPy code and the result of the chosen operation', async ({ page }) => {
    const playground = await openCalculator(page);
    const readout = playground.locator('.playground-readout');
    await expect(readout).toContainText('NumPy code: a + b');
    await expect(readout).toContainText('Result: [3 5 7 8 7]');

    await playground.getByLabel('Operation', { exact: true }).selectOption('dot');
    await expect(readout).toContainText('NumPy code: a @ b');
    await expect(readout).toContainText('Result: 40');

    await playground.getByLabel('Operation', { exact: true }).selectOption('filter');
    await expect(readout).toContainText('Result: [4 6]');
  });

  test('typing a number changes the result; an emptied box counts as 0 and never shows NaN', async ({ page }) => {
    const playground = await openCalculator(page);
    const first = playground.getByLabel('a, position 0');
    await first.fill('9');
    await expect(playground.locator('.playground-readout')).toContainText('[11  5  7  8  7]');
    await first.fill('');
    await expect(playground.locator('.playground-readout')).toContainText('[2 5 7 8 7]');
    await expect(playground).not.toContainText('NaN');
  });
});

test.describe('what is machine learning lesson', () => {
  const url = '/topics/starter/what-is-ml/';

  test('predict a number: the answer follows the chosen input, and a click adds an example', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const readout = playground.locator('.playground-readout');
    await expect(readout).toHaveText('For the new input x = 5, the model predicts y = 4.68.');
    await playground.locator('#input-slider-input').fill('8');
    await expect(readout).toContainText('x = 8, the model predicts y = 6.99');

    const before = await playground.locator('.plot2d-box .plot-point').count();
    await clickInGraph(page, playground, 0.2, 0.1);
    await expect(playground.locator('.plot2d-box .plot-point')).toHaveCount(before + 1);
  });

  test('choose a group: the graph is coloured by group and the dragged point is sorted', async ({ page }) => {
    const playground = await openPlayground(page, url);
    await playground.getByLabel('Task', { exact: true }).selectOption('group');
    await expect(playground.locator('canvas.plot-heat')).toBeVisible();
    await expect(playground.locator('.playground-readout')).toContainText('The model puts it in that group.');
  });

  test('find groups: k-means can be played back and the number of groups changed', async ({ page }) => {
    const playground = await openPlayground(page, url);
    await playground.getByLabel('Task', { exact: true }).selectOption('clusters');
    const label = playground.locator('.playback-label');
    await expect(label).toHaveText('Step 6 of 6 · the groups no longer change');
    await playground.getByRole('button', { name: 'First', exact: true }).click();
    await expect(label).toHaveText('Step 0 of 6');
    await playground.locator('#groups-slider-input').fill('4');
    await expect(playground.locator('.plot2d-box .plot-point')).toHaveCount(36 + 4);
    await expect(playground).not.toContainText('NaN');
  });
});

test('NumPy basics: on a phone the five number boxes of an array stay in one row', async ({ page }) => {
  await page.setViewportSize({ width: 360, height: 740 });
  await page.goto('/topics/starter/numpy-basics/');
  const boxes = page.locator('.array-row').first().locator('input');
  await boxes.first().scrollIntoViewIfNeeded();
  const tops = await boxes.evaluateAll((inputs) => inputs.map((input) => Math.round(input.getBoundingClientRect().top)));
  expect(new Set(tops).size).toBe(1);
  const row = (await page.locator('.array-row').first().boundingBox())!;
  const last = (await boxes.last().boundingBox())!;
  expect(last.x + last.width).toBeLessThanOrEqual(row.x + row.width + 1);
});

test('a square graph stays square on a 1024 x 768 projector in classroom mode, so distances look right', async ({ page }) => {
  await page.setViewportSize({ width: 1024, height: 768 });
  await page.addInitScript(() => localStorage.setItem('mleasy-classroom', 'on'));
  for (const url of ['/topics/starter/what-is-ml/', '/topics/starter/vectors-and-matrices/']) {
    await page.goto(url);
    const box = page.locator('.plot-square .plot2d-box').first();
    await box.scrollIntoViewIfNeeded();
    const size = (await box.boundingBox())!;
    expect(Math.abs(size.width - size.height), url).toBeLessThanOrEqual(2);
    expect(size.height, url).toBeLessThanOrEqual(768 * 0.62);
  }
});

test('NumPy basics: a negative number can be typed into a box, key by key', async ({ page }) => {
  await page.goto('/topics/starter/numpy-basics/');
  const playground = page.locator('.playground').first();
  await playground.scrollIntoViewIfNeeded();
  await page.waitForSelector('.playground >> xpath=ancestor::astro-island[not(@ssr)]');
  const first = playground.getByLabel('a, position 0');
  await first.click();
  await first.press('Control+a');
  await first.press('Delete');
  await first.pressSequentially('-5');
  await expect(first).toHaveValue('-5');
  await expect(playground.locator('.playground-readout')).toContainText('[-3  5  7  8  7]');

  // leaving a box empty or half typed shows the number that is really used
  await first.press('Control+a');
  await first.press('Delete');
  await first.blur();
  await expect(first).toHaveValue('0');
  await expect(playground).not.toContainText('NaN');
});
