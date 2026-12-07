import { expect, test } from '@playwright/test';
import { openPlayground } from './helpers';

const INFERENCE_URLS = [
  '/topics/inference/maximum-likelihood/',
  '/topics/inference/confidence-intervals/',
  '/topics/inference/hypothesis-tests/',
  '/topics/inference/choosing-a-test/',
  '/topics/inference/regression-table/',
  '/topics/inference/bootstrap-permutation/',
];

test.describe('statistical inference lessons', () => {
  test('maximum likelihood estimation switches between Bernoulli and Gaussian models cleanly', async ({ page }) => {
    const playground = await openPlayground(page, INFERENCE_URLS[0]);
    const readout = playground.locator('.playground-readout');
    await expect(readout).toContainText('0.700');

    await playground.getByRole('button', { name: 'Normal commute times (μ, σ)' }).click();
    await expect(readout).toContainText('19.0');
    expect(await page.locator('main').innerText()).not.toMatch(/\bNaN\b|\bInfinity\b|\bundefined\b/);
  });

  test('confidence intervals updates coverage on resample and avoids bounds overflow in Wilson mode', async ({ page }) => {
    const playground = await openPlayground(page, INFERENCE_URLS[1]);
    const readout = playground.locator('.playground-readout');
    await expect(readout).toContainText('/ 30');

    await playground.getByRole('button', { name: 'Draw 30 new samples' }).click();
    await expect(readout).toContainText('target 95%');

    await playground.getByRole('button', { name: 'Proportion CI: Wald vs Wilson' }).click();
    await expect(readout).toContainText('Wald spills past [0, 1]; Wilson stays valid.');
  });

  test('hypothesis tests compares single-test power with Bonferroni and Benjamini-Hochberg', async ({ page }) => {
    const playground = await openPlayground(page, INFERENCE_URLS[2]);
    const readout = playground.locator('.playground-readout');
    await expect(readout).toContainText('0.0455');

    await playground.getByRole('button', { name: 'Multiple testing (Bonferroni vs BH)' }).click();
    await expect(readout).toContainText('BH false positives');
  });

  test('choosing a test shows Welch vs Mann-Whitney outlier contrast and 2x2 chi-square table', async ({ page }) => {
    const playground = await openPlayground(page, INFERENCE_URLS[3]);
    const readout = playground.locator('.playground-readout');
    await expect(readout).toContainText('0.0015');

    await playground.getByRole('button', { name: '2×2 count table (Chi-square test)' }).click();
    await expect(readout).toContainText('7.273');
    await expect(playground.locator('table')).toContainText('22.0');
  });

  test('regression table updates statsmodels-matched OLS table across presets and band toggles', async ({ page }) => {
    const playground = await openPlayground(page, INFERENCE_URLS[4]);
    const readout = playground.locator('.playground-readout');
    await expect(readout).toContainText('5.357');
    await expect(playground.locator('table')).toContainText('28.927');

    await playground.getByRole('button', { name: 'Flat noise cloud' }).click();
    await expect(readout).not.toContainText('5.357');
  });

  test('bootstrap and permutation switches between bootstrap outlier stress and exact permutation test', async ({ page }) => {
    const playground = await openPlayground(page, INFERENCE_URLS[5]);
    const readout = playground.locator('.playground-readout');
    await expect(readout).toContainText('26.17');

    await playground.getByRole('button', { name: 'Median' }).click();
    await expect(readout).toContainText('26.00');

    await playground.getByRole('button', { name: 'Permutation hypothesis test' }).click();
    await expect(readout).toContainText('0.0043');
  });

  test('all 6 inference pages fit cleanly at 390px mobile and Classroom mode with zero console errors', async ({ page }) => {
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    page.on('console', (msg) => {
      if (msg.type() === 'error') errors.push(msg.text());
    });

    await page.setViewportSize({ width: 390, height: 844 });
    for (const url of INFERENCE_URLS) {
      await openPlayground(page, url);
      const overflow = await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth + 1);
      expect(overflow, `390px mobile overflow on ${url}`).toBe(false);
    }

    await page.setViewportSize({ width: 1024, height: 768 });
    await page.addInitScript(() => localStorage.setItem('mleasy-classroom', 'on'));
    await openPlayground(page, INFERENCE_URLS[4]);
    await expect(page.locator('html')).toHaveAttribute('data-classroom', 'on');
    const classOverflow = await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth + 1);
    expect(classOverflow, '1024x768 Classroom overflow on regression-table').toBe(false);
    expect(errors).toEqual([]);
  });
});
