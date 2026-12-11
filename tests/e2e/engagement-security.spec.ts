import { expect, test } from '@playwright/test';

test.describe('Security hardening, guided experiments, study progress, and method finder', () => {
  test('emits explicit CSP sub-directives, SHA-384 SRI on _astro assets, and security.txt', async ({ page, request }) => {
    const secRes = await request.get('/.well-known/security.txt');
    expect(secRes.status()).toBe(200);
    const secText = await secRes.text();
    expect(secText).toContain('Contact: https://github.com/Trishit-Pal/MLEasy/security/advisories/new');
    expect(secText).toContain('Canonical: https://ml-easy.vercel.app/.well-known/security.txt');

    await page.goto('/topics/experiments/ab-testing/');
    const csp = await page.locator('meta[http-equiv="content-security-policy"]').getAttribute('content');
    expect(csp).toBeTruthy();
    expect(csp).toContain("connect-src 'self'");
    expect(csp).toContain("worker-src 'self'");
    expect(csp).toContain("frame-src 'none'");
    expect(csp).toContain("media-src 'none'");

    const sriTags = await page.evaluate(() => {
      const links = [...document.querySelectorAll('link[href^="/_astro/"]')].map((el) => ({
        tag: 'link',
        href: el.getAttribute('href'),
        integrity: el.getAttribute('integrity'),
      }));
      const scripts = [...document.querySelectorAll('script[src^="/_astro/"]')].map((el) => ({
        tag: 'script',
        src: el.getAttribute('src'),
        integrity: el.getAttribute('integrity'),
      }));
      return [...links, ...scripts];
    });
    expect(sriTags.length).toBeGreaterThan(0);
    for (const item of sriTags) {
      expect(item.integrity).toMatch(/^sha384-[A-Za-z0-9+/=]+$/);
    }
  });

  test('guided "Try This" experiment chips apply controls, show takeaway, and clear on Reset', async ({ page }) => {
    await page.goto('/topics/experiments/ab-testing/');
    const frame = page.locator('#pg-size-an-a-b-test-and-read-the-result');
    await frame.scrollIntoViewIfNeeded();

    const presetBtn = frame.getByRole('button', { name: 'Half MDE (+1 pp)' });
    await expect(presetBtn).toBeEnabled();
    await presetBtn.click();

    await expect(presetBtn).toHaveAttribute('aria-pressed', 'true');
    const takeaway = frame.locator('.playground-takeaway');
    await expect(takeaway).toContainText('4x');

    const mdeSlider = frame.locator('#ab-mde-slider-input');
    await expect(mdeSlider).toHaveValue('0.01');

    // Wait past programmatic application window, then change slider manually and verify stale takeaway clears.
    await page.waitForTimeout(180);
    await mdeSlider.fill('0.03');
    await expect(takeaway).toHaveCount(0);
    await expect(presetBtn).toHaveAttribute('aria-pressed', 'false');

    await presetBtn.click();
    await expect(takeaway).toContainText('4x');
    await frame.getByRole('button', { name: 'Reset' }).click();
    await expect(takeaway).toHaveCount(0);
  });

  test('tracks last lesson on Home progress bar and supports offline JSON import/export on /review/', async ({ page }) => {
    await page.goto('/topics/experiments/ab-testing/');
    await page.waitForFunction(() => Boolean(window.localStorage.getItem('mleasy-last-lesson')));

    await page.goto('/');
    const progressPanel = page.locator('#home-progress');
    await expect(progressPanel).toBeVisible();
    const continueLink = page.locator('#home-continue-link');
    await expect(continueLink).toContainText('Continue: A/B testing');
    await expect(continueLink).toHaveAttribute('href', '/topics/experiments/ab-testing/');

    await page.goto('/review/');
    const backupPayload = JSON.stringify({
      version: 1,
      exportedAt: '2026-01-01T00:00:00Z',
      quiz: {
        'experiments/ab-testing': { right: 5, total: 5, missed: [] },
      },
      checklist: ['numpy-random'],
      lastLesson: {
        slug: 'experiments/ab-testing',
        title: 'A/B testing',
        visitedAt: '2026-01-01T00:00:00Z',
      },
    });
    const fileInput = page.locator('input[type="file"][aria-label="Import progress JSON file"]');
    await fileInput.setInputFiles({
      name: 'mleasy-progress.json',
      mimeType: 'application/json',
      buffer: Buffer.from(backupPayload, 'utf8'),
    });

    await expect(page.locator('.review-backup-status')).toContainText('Restored 1 quiz and 1 checklist item.');
    await expect(page.locator('[data-lesson="experiments/ab-testing"] .review-badge')).toContainText('5/5 perfect');
    await expect(page.locator('.sidebar a[href="/topics/experiments/ab-testing/"]')).toHaveAttribute('data-done', 'true');
  });

  test('MethodFinder on /compare/ filters ML and statistical methods cleanly at 390px', async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto('/compare/');

    const finder = page.locator('.method-finder');
    await expect(finder).toBeVisible();

    await finder.getByRole('button', { name: 'Compare groups or test a claim' }).click();
    await expect(finder.locator('.finder-card', { hasText: 'Choosing a statistical test' })).toBeVisible();

    await finder.getByRole('button', { name: 'Skewed or non-normal data' }).click();
    await expect(finder.locator('.finder-match-pill').first()).toContainText('Skewed or non-normal data');

    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
    expect(overflow).toBeLessThanOrEqual(1);
  });
});
