import { expect, test } from '@playwright/test';
import { openPlayground } from './helpers';

const M11_URLS = [
  '/topics/probability/markov-chains-monte-carlo/',
  '/topics/inference/bayesian-inference/',
  '/topics/experiments/ab-testing/',
  '/topics/experiments/ab-testing-pitfalls/',
  '/topics/experiments/roc-auc-calibration/',
];

test.describe('Milestone 11: Markov, Bayesian and experimentation lessons', () => {
  test('Markov and Monte Carlo converges regardless of starting weather and runs Monte Carlo darts', async ({ page }) => {
    const playground = await openPlayground(page, M11_URLS[0]);
    const readout = playground.locator('.playground-readout');
    await expect(readout).toContainText('Sunny');

    await playground.getByRole('button', { name: 'Monte Carlo darts estimating π' }).click();
    await expect(readout).toContainText('π̂ ≈');
    expect(await page.locator('main').innerText()).not.toMatch(/\bNaN\b|\bInfinity\b|\bundefined\b/);
  });

  test('Bayesian inference updates Beta prior and equates MAP to MLE under flat Beta(1,1)', async ({ page }) => {
    const playground = await openPlayground(page, M11_URLS[1]);
    const readout = playground.locator('.playground-readout');
    await expect(readout).toContainText('Beta(16, 8)');

    await playground.getByRole('button', { name: 'Flat Beta(1, 1)' }).click();
    await expect(readout).toContainText('Beta(15, 7)');
    await expect(playground.locator('.metric-tiles')).toContainText('0.700 vs 0.700');
  });

  test('A/B testing computes 3,841 sample size and runs a simulated experiment decision', async ({ page }) => {
    const playground = await openPlayground(page, M11_URLS[2]);
    const readout = playground.locator('.playground-readout');
    await expect(readout).toContainText('3,841');

    await playground.getByRole('button', { name: '2. Simulate A/B run & decide' }).click();
    await expect(readout).toContainText('Diff =');
  });

  test('A/B pitfalls reveals peeking false-win inflation and 40.1% multi-metric alarms', async ({ page }) => {
    const playground = await openPlayground(page, M11_URLS[3]);
    const readout = playground.locator('.playground-readout');
    await expect(readout).toContainText('false wins');

    await playground.getByRole('button', { name: 'Multiple guardrail metrics' }).click();
    await expect(readout).toContainText('40.1%');
  });

  test('ROC, AUC and calibration separates ranking from log loss and demonstrates class imbalance', async ({ page }) => {
    const playground = await openPlayground(page, M11_URLS[4]);
    const readout = playground.locator('.playground-readout');
    await expect(readout).toContainText('0.8333');
    await expect(readout).toContainText('0.5855');

    await playground.getByRole('button', { name: 'Class imbalance: Precision vs ROC' }).click();
    await expect(readout).toContainText('Precision drops');
  });

  test('all 5 Milestone 11 lessons fit cleanly at 390px mobile and Classroom mode with zero console errors', async ({ page }) => {
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    page.on('console', (msg) => {
      if (msg.type() === 'error') errors.push(msg.text());
    });

    await page.setViewportSize({ width: 390, height: 844 });
    for (const url of M11_URLS) {
      await openPlayground(page, url);
      const overflow = await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth + 1);
      expect(overflow, `390px mobile overflow on ${url}`).toBe(false);
    }

    await page.setViewportSize({ width: 1024, height: 768 });
    await page.addInitScript(() => localStorage.setItem('mleasy-classroom', 'on'));
    await openPlayground(page, M11_URLS[3]);
    await expect(page.locator('html')).toHaveAttribute('data-classroom', 'on');
    const classOverflow = await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth + 1);
    expect(classOverflow, '1024x768 Classroom overflow').toBe(false);
    expect(errors).toEqual([]);
  });
});
