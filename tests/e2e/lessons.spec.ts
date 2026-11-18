import { expect, test, type Locator, type Page } from '@playwright/test';

// One entry per finished lesson (besides Linear regression, which has its own spec file).
const LESSONS = [
  '/topics/optimization/gradient-descent/',
  '/topics/optimization/momentum/',
  '/topics/optimization/adagrad-rmsprop/',
  '/topics/optimization/adam/',
  '/topics/optimization/learning-rate-schedules/',
  '/topics/optimization/stochastic-gradient-descent/',
  '/topics/core/overfitting-underfitting/',
  '/topics/core/train-test-split/',
];

/** Opens a lesson and waits until its first playground is live, with the 2D graph in the middle of the screen. */
async function openPlayground(page: Page, url: string): Promise<Locator> {
  await page.goto(url);
  const playground = page.locator('.playground').first();
  await playground.scrollIntoViewIfNeeded();
  await page.waitForSelector('.playground >> xpath=ancestor::astro-island[not(@ssr)]');
  await playground.locator('.plot2d-box').first().evaluate((el) => el.scrollIntoView({ block: 'center', behavior: 'instant' }));
  return playground;
}

for (const url of LESSONS) {
  test.describe(url, () => {
    test('loads with no errors, nothing from another server, and no broken numbers', async ({ page }) => {
      const errors: string[] = [];
      const outside: string[] = [];
      page.on('console', (message) => message.type() === 'error' && errors.push(message.text()));
      page.on('pageerror', (error) => errors.push(error.message));
      page.on('request', (request) => {
        const target = new URL(request.url());
        if (target.protocol.startsWith('http') && target.hostname !== 'localhost') outside.push(request.url());
      });

      await openPlayground(page, url);
      for (const part of await page.locator('.surface3d, .quiz, .pager').all()) await part.scrollIntoViewIfNeeded();
      await page.waitForTimeout(500);

      expect(errors).toEqual([]);
      expect(outside).toEqual([]);
      const text = await page.locator('main').innerText();
      expect(text).not.toMatch(/\bNaN\b|\bInfinity\b|\bundefined\b/);
      expect(await page.locator('img').evaluateAll((images) => (images as HTMLImageElement[]).every((img) => img.complete && img.naturalWidth > 0))).toBe(true);
    });

    test('does not scroll sideways on a phone', async ({ page }) => {
      await page.setViewportSize({ width: 390, height: 844 });
      await openPlayground(page, url);
      const sideways = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
      expect(sideways).toBeLessThanOrEqual(0);
    });

    test('has five quiz questions and a summary card', async ({ page }) => {
      await page.goto(url);
      await expect(page.locator('.quiz > li')).toHaveCount(5);
      await expect(page.locator('.summary-card section')).toHaveCount(4);
    });
  });
}

test.describe('optimizer playground (Gradient descent lesson)', () => {
  const url = '/topics/optimization/gradient-descent/';

  test('steps that are too big give the warning and the table says "blew up"', async ({ page }) => {
    const playground = await openPlayground(page, url);
    await playground.getByLabel('Surface', { exact: true }).selectOption('valley');
    await playground.locator('#lr-slider-input').fill('0.3');

    await expect(playground.locator('.playground-message')).toHaveText(
      'The steps got too big and Gradient descent blew up. Try a smaller learning rate.',
    );
    await expect(playground.locator('.optimizer-table tbody tr').first()).toContainText('blew up');
    await expect(playground).not.toContainText('NaN');
  });

  test('clicking the map moves the start of the walk there', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const start = playground.locator('.plot-point').first();
    const before = await start.boundingBox();
    const frame = (await playground.locator('.plot-frame').first().boundingBox())!;

    await page.mouse.click(frame.x + frame.width * 0.8, frame.y + frame.height * 0.8);

    const after = await start.boundingBox();
    expect(Math.abs(after!.x - before!.x)).toBeGreaterThan(50);
    expect(Math.abs(after!.x + after!.width / 2 - (frame.x + frame.width * 0.8))).toBeLessThan(6);
  });

  test('playback shortens the path when stepping back to the first step', async ({ page }) => {
    const playground = await openPlayground(page, url);
    await expect(playground.locator('.playback-label').first()).toHaveText('Step 50 of 50');
    await playground.getByRole('button', { name: 'First', exact: true }).click();
    await expect(playground.locator('.playback-label').first()).toHaveText('Step 0 of 50');
    await expect(playground.locator('.optimizer-table tbody td').first()).toHaveText('25'); // the height at the start of the bowl
  });
});

test.describe('learning rate schedules lesson', () => {
  const url = '/topics/optimization/learning-rate-schedules/';

  test('picking a schedule changes the result and draws the learning rate graph', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const result = playground.locator('.optimizer-table tbody td').nth(1);
    await expect(result).toHaveText('not reached'); // constant 0.1 jumps across the valley for ever

    await playground.getByLabel('Schedule', { exact: true }).selectOption('step');
    await expect(result).toHaveText('26 steps');

    await playground.getByLabel('Schedule', { exact: true }).selectOption('cosine');
    await expect(result).toHaveText('24 steps');
    await expect(playground.locator('.plot-small .plot-path-line')).toHaveCount(1);
  });
});

test.describe('stochastic gradient descent lesson', () => {
  const url = '/topics/optimization/stochastic-gradient-descent/';

  test('the table counts the points each walker has looked at', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const seen = playground.locator('.optimizer-table tbody tr td:last-child');
    await expect(seen).toHaveText(['3,000', '500', '100']);

    await playground.locator('#batch-slider-input').fill('20');
    await expect(seen).toHaveText(['3,000', '2,000', '100']);
    await expect(playground.locator('.optimizer-table tbody tr').nth(1)).toContainText('Mini-batch of 20 points');
  });

  test('"shuffle again" changes the shaky paths', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const onePointPath = playground.locator('.plot2d-box').first().locator('.plot-path.series-2 .plot-path-line');
    const before = await onePointPath.getAttribute('points');
    await playground.getByRole('button', { name: 'Shuffle again' }).click();
    expect(await onePointPath.getAttribute('points')).not.toBe(before);
  });

  test('a learning rate that is too big gives the warning', async ({ page }) => {
    const playground = await openPlayground(page, url);
    await playground.locator('#lr-slider-input').fill('1.1');
    await expect(playground.locator('.playground-message')).toContainText('blew up. Try a smaller learning rate.');
    await expect(playground).not.toContainText('NaN');
  });
});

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
