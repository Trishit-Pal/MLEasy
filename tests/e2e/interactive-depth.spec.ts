import { expect, test } from '@playwright/test';

test.describe('Interactive depth: /formulas/, quiz review, and keyboard shortcuts', () => {
  test('/formulas/ renders symbol key and inline-math "In words" with zero raw TeX leaks, reveals hash targets when filtered, and has no overflow', async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto('/formulas/');

    await expect(page.locator('h1')).toHaveText('Formula and notation quick reference');
    await expect(page.locator('.katex-error')).toHaveCount(0);

    const symbolRows = await page.locator('.symbol-table tbody tr').count();
    expect(symbolRows).toBeGreaterThanOrEqual(20);

    const totalCards = await page.locator('.formula-card').count();
    expect(totalCards).toBeGreaterThan(100);

    // Inline math inside "In words:" is rendered via KaTeX with zero raw backslash macros in visible text
    const allWordsText = (await page.locator('.formula-words').allInnerTexts()).join('\n');
    expect(allWordsText).not.toMatch(/\\(?:alpha|beta|gamma|sigma|div|binom|text|hat|bar)\b/);

    // Filter by query and section
    await page.fill('#formula-query', 'entropy');
    const filteredVisible = await page.locator('.formula-card:not([hidden])').count();
    expect(filteredVisible).toBeGreaterThan(0);
    expect(filteredVisible).toBeLessThan(totalCards);

    // Same-page hash jump to a filtered-out starter formula automatically resets filters and reveals the card
    await page.evaluate(() => {
      window.location.hash = '#starter-what-is-ml--1';
    });
    await expect(page.locator('#starter-what-is-ml--1')).toBeVisible();
    await expect(page.locator('#formula-query')).toHaveValue('');

    // Verify zero horizontal overflow at 390px and in classroom mode
    const overflow390 = await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth + 1);
    expect(overflow390).toBe(false);

    await page.setViewportSize({ width: 1280, height: 800 });
    await page.getByRole('button', { name: 'Classroom mode' }).click();
    const overflowClassroom = await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth + 1);
    expect(overflowClassroom).toBe(false);
  });

  test('Quiz.tsx preserves missed state across Retry missed, keeps resolved feedback visible on /review/, and clears cleanly', async ({ page }) => {
    await page.goto('/topics/starter/what-is-ml/#quiz');

    const quizSection = page.locator('.quiz-wrap');
    await quizSection.scrollIntoViewIfNeeded();
    const questions = quizSection.locator('.quiz > li');
    await expect(questions).toHaveCount(5);

    // Answer question 1 right (wait for client:visible hydration on first click), question 2 wrong
    const q1Buttons = questions.nth(0).locator('.quiz-options button');
    await expect(async () => {
      await q1Buttons.nth(0).click();
      await expect(questions.nth(0).locator('.quiz-why strong')).toBeVisible({ timeout: 500 });
    }).toPass();
    const q1Right = (await questions.nth(0).locator('.quiz-why strong').getAttribute('data-result')) === 'right';

    if (!q1Right) {
      await questions.nth(0).getByRole('button', { name: 'Try again' }).click();
      await q1Buttons.nth(1).click();
      if ((await questions.nth(0).locator('.quiz-why strong').getAttribute('data-result')) !== 'right') {
        await questions.nth(0).getByRole('button', { name: 'Try again' }).click();
        await q1Buttons.nth(2).click();
        if ((await questions.nth(0).locator('.quiz-why strong').getAttribute('data-result')) !== 'right') {
          await questions.nth(0).getByRole('button', { name: 'Try again' }).click();
          await q1Buttons.nth(3).click();
        }
      }
    }

    // Ensure question 2 is answered wrong
    const q2Buttons = questions.nth(1).locator('.quiz-options button');
    await q2Buttons.nth(0).click();
    if ((await questions.nth(1).locator('.quiz-why strong').getAttribute('data-result')) === 'right') {
      await questions.nth(1).getByRole('button', { name: 'Try again' }).click();
      await q2Buttons.nth(1).click();
    }

    await expect(quizSection.locator('.quiz-score')).toContainText('Answered 2 of 5');
    await expect(quizSection.locator('.quiz-score')).toContainText('1 right');

    // Click Retry missed (1) and leave WITHOUT re-answering: missed question must STILL be persisted on /review/
    await quizSection.getByRole('button', { name: /Retry missed/ }).click();
    await expect(quizSection.locator('.quiz-score')).toContainText('Answered 1 of 5');

    // Visit /review/ and verify the missed question is queued
    await page.goto('/review/');
    await expect(page.locator('.metric-tiles')).toContainText('1 / 61');
    const missedCard = page.locator('.review-question-card').first();
    await expect(missedCard).toBeVisible();

    // Answer the missed question right inline on /review/: card must stay mounted showing "Correct." feedback!
    const reviewOpts = missedCard.locator('.quiz-options button');
    for (let i = 0; i < 4; i++) {
      await reviewOpts.nth(i).click();
      const res = await missedCard.locator('.quiz-why strong').getAttribute('data-result');
      if (res === 'right') break;
      await missedCard.getByRole('button', { name: 'Try again' }).click();
    }
    await expect(missedCard.locator('.quiz-why strong')).toHaveText('Correct.');
    await expect(page.getByRole('button', { name: 'Hide resolved' })).toBeVisible();
    await page.getByRole('button', { name: 'Hide resolved' }).click();
    await expect(page.locator('.review-question-card')).toHaveCount(0);

    // Clear quiz history via two-step confirmation
    await page.getByRole('button', { name: 'Clear quiz history' }).click();
    await page.getByRole('button', { name: 'Yes, clear all' }).click();
    await expect(page.locator('.metric-tiles')).toContainText('0 / 61');
  });

  test('Keyboard shortcuts close non-empty search on first Escape, restore focus on ? dialog Escape, and navigate with [ / ] and g+f', async ({ page }) => {
    await page.goto('/topics/starter/numpy-basics/');

    // Typing inside search input must not trigger shortcuts, and first Escape must close the search dialog
    await page.getByRole('button', { name: 'Search' }).click();
    await page.fill('#site-search-input', '?]');
    await expect(page.locator('#shortcuts-dialog')).not.toBeVisible();
    await page.keyboard.press('Escape');
    await expect(page.locator('#site-search')).not.toBeVisible();

    // Open shortcuts via header button, press Escape, and verify focus returns to #shortcuts-open
    const shortcutsBtn = page.locator('#shortcuts-open');
    await shortcutsBtn.focus();
    await shortcutsBtn.click();
    await expect(page.locator('#shortcuts-dialog')).toBeVisible();
    await page.keyboard.press('Escape');
    await expect(page.locator('#shortcuts-dialog')).not.toBeVisible();
    await expect(shortcutsBtn).toBeFocused();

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
