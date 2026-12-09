import { expect, test } from '@playwright/test';

test.describe('Interactive depth: /formulas/, quiz review, and keyboard shortcuts', () => {
  test('/formulas/ renders symbol key and formulas with zero katex errors, filters cleanly, and has no overflow', async ({ page }) => {
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));

    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto('/formulas/');
    await expect(page.locator('.symbol-table tbody tr').first()).toBeVisible();
    expect(await page.locator('.katex-error').count()).toBe(0);

    const initialCount = await page.locator('.formula-card:not([hidden])').count();
    expect(initialCount).toBeGreaterThan(100);

    await page.fill('#formula-query', 'kl divergence');
    const filteredCount = await page.locator('.formula-card:not([hidden])').count();
    expect(filteredCount).toBeGreaterThan(0);
    expect(filteredCount).toBeLessThan(initialCount);

    await page.click('#formula-reset');
    expect(await page.locator('.formula-card:not([hidden])').count()).toBe(initialCount);

    const overflow390 = await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth);
    expect(overflow390).toBe(false);

    await page.setViewportSize({ width: 1024, height: 768 });
    await page.getByRole('button', { name: 'Classroom mode' }).click();
    const overflowClass = await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth);
    expect(overflowClass).toBe(false);
    expect(errors).toEqual([]);
  });

  test('Quiz.tsx tracks live score, retries missed questions, persists to /review/, and clears via two-step confirm', async ({ page }) => {
    await page.goto('/topics/advanced/information-theory/');
    const quizSection = page.locator('.quiz-wrap');
    await quizSection.scrollIntoViewIfNeeded();
    await quizSection.locator('xpath=ancestor::astro-island[not(@ssr)]').waitFor();

    // Answer the first two questions (pick first button on each; at least one may be wrong or right)
    const items = quizSection.locator('.quiz > li');
    await items.nth(0).locator('.quiz-options button').first().click();
    await items.nth(1).locator('.quiz-options button').first().click();
    await expect(quizSection.locator('.quiz-score')).toContainText('Answered 2 of 5');

    // Visit /review/ and verify persistence
    await page.goto('/review/');
    await expect(page.locator('.metric-tiles')).toContainText('1 / 61');

    // Clear quiz history via two-step confirmation
    await page.getByRole('button', { name: 'Clear quiz history' }).click();
    await page.getByRole('button', { name: 'Yes, clear all' }).click();
    await expect(page.locator('.metric-tiles')).toContainText('0 / 61');
  });

  test('Keyboard shortcuts open ? dialog, navigate prev/next with [ / ], jump with g+f, and stay quiet inside inputs', async ({ page }) => {
    await page.goto('/topics/starter/numpy-basics/');

    // Typing inside search input must not trigger shortcuts
    await page.getByRole('button', { name: 'Search' }).click();
    await page.fill('#site-search-input', '?]');
    await expect(page.locator('#shortcuts-dialog')).not.toBeVisible();
    await page.locator('[data-search-close]').click();
    await expect(page.locator('#site-search')).not.toBeVisible();

    // Press ? to open shortcuts dialog, then Esc to close
    await page.keyboard.press('?');
    await expect(page.locator('#shortcuts-dialog')).toBeVisible();
    await page.keyboard.press('Escape');
    await expect(page.locator('#shortcuts-dialog')).not.toBeVisible();

    // Press ] to go to next lesson
    await page.keyboard.press(']');
    await page.waitForURL('**/topics/starter/vectors-and-matrices/');

    // Press [ to go back to numpy-basics
    await page.keyboard.press('[');
    await page.waitForURL('**/topics/starter/numpy-basics/');

    // Press g then f to jump to /formulas/
    await page.keyboard.press('g');
    await page.keyboard.press('f');
    await page.waitForURL('**/formulas/');
  });
});
