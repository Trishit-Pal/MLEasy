import { expect, test } from '@playwright/test';
import { openPlayground } from './helpers';

// The lessons of the Optimization section.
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
