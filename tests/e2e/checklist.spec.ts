import { expect, test } from '@playwright/test';
import type { Page } from '@playwright/test';
import { CHECKLIST, PLANNED, allChecklistTopics } from '../../src/data/checklist';
import { allTopics } from '../../src/data/sections';

const TOTAL = allChecklistTopics().length;
const FIRST_SECTION = CHECKLIST.find((section) => section.id === 'descriptive')!;
const FIRST_ID = FIRST_SECTION.topics[0].id;
const STORAGE_KEY = 'mleasy-checklist';

const stored = (page: Page) => page.evaluate((key) => localStorage.getItem(key), STORAGE_KEY);

function collectErrors(page: Page): string[] {
  const errors: string[] = [];
  page.on('console', (message) => message.type() === 'error' && errors.push(message.text()));
  page.on('pageerror', (error) => errors.push(error.message));
  return errors;
}

const IN_SITE_MAP = new Set(allTopics().map((topic) => topic.slug));
const isLink = (slug: string) => IN_SITE_MAP.has(slug) && !PLANNED.includes(slug);

test.describe('the checklist page', () => {
  test('has 139 rows, no console error and nothing from another server', async ({ page }) => {
    const errors = collectErrors(page);
    const outside: string[] = [];
    page.on('request', (request) => {
      const target = new URL(request.url());
      if (target.protocol.startsWith('http') && target.hostname !== 'localhost') outside.push(request.url());
    });

    await page.goto('/checklist/');
    await expect(page.locator('li[data-topic]')).toHaveCount(139);
    expect(TOTAL).toBe(139);
    await expect(page.locator('#checklist-total')).toHaveText('0 of 139 done');
    await expect(page.locator('#checklist-storage-note')).toBeHidden();
    await expect(page.locator('noscript p')).toHaveCount(0); // the warning is only for a browser without JavaScript
    const text = await page.locator('main').innerText();
    expect(text).not.toMatch(/\bNaN\b|\bInfinity\b|\bundefined\b/);
    expect(errors).toEqual([]);
    expect(outside).toEqual([]);
  });

  test('shows the legend, the depth of a row, its "You can" line and the "Study later" group', async ({ page }) => {
    await page.goto('/checklist/');
    const legend = page.locator('.depth-legend');
    await expect(legend).toContainText('Basic understanding');
    await expect(legend).toContainText('Working knowledge');
    await expect(legend).toContainText('Strong understanding');
    const row = page.locator(`li[data-topic="${FIRST_ID}"]`);
    await expect(row.locator('.depth')).toHaveText(/understanding|knowledge/);
    await expect(row.locator('.can-do')).toHaveText(/^You can: /);
    await expect(row.locator('.where')).not.toBeEmpty();

    // the heading comes before the first row that is not essential, and after the essential ones
    const firstLater = FIRST_SECTION.topics.find((topic) => !topic.essential)!;
    expect(firstLater).toBeDefined();
    const section = page.locator(`section[data-section="${FIRST_SECTION.id}"]`);
    await expect(section.locator('h3')).toHaveText('Study later');
    const order = await section.evaluate(
      (el, ids) => {
        const heading = el.querySelector('h3')!;
        const follows = (id: string) =>
          Boolean(heading.compareDocumentPosition(el.querySelector(`li[data-topic="${id}"]`)!) & Node.DOCUMENT_POSITION_FOLLOWING);
        return { later: follows(ids.later), essential: follows(ids.essential) };
      },
      { later: firstLater.id, essential: FIRST_ID },
    );
    expect(order).toEqual({ later: true, essential: false });
  });

  test('a tick changes the counts, and it is kept after a reload until it is cleared', async ({ page }) => {
    await page.goto('/checklist/');
    const section = page.locator(`section[data-section="${FIRST_SECTION.id}"]`);
    expect(FIRST_SECTION.topics.length).toBe(10);
    await expect(section.locator('.checklist-count')).toHaveText('0 of 10 done');

    await page.locator(`#tick-${FIRST_ID}`).check();
    await expect(section.locator('.checklist-count')).toHaveText('1 of 10 done');
    await expect(page.locator('#checklist-total')).toHaveText('1 of 139 done');
    await expect(page.locator('#checklist-total')).toHaveAttribute('aria-live', 'polite');

    await page.reload();
    await expect(page.locator(`#tick-${FIRST_ID}`)).toBeChecked();
    await expect(page.locator('#checklist-total')).toHaveText('1 of 139 done');

    await page.locator(`#tick-${FIRST_ID}`).uncheck();
    await expect(page.locator('#checklist-total')).toHaveText('0 of 139 done');
    await page.reload();
    await expect(page.locator(`#tick-${FIRST_ID}`)).not.toBeChecked();
    await expect(page.locator('li[data-topic] input:checked')).toHaveCount(0);
  });

  test('saved ticks show their count on load, and later changes are announced politely', async ({ page }) => {
    const second = FIRST_SECTION.topics[1].id;
    await page.addInitScript(([key, value]) => localStorage.setItem(key, value), [STORAGE_KEY, JSON.stringify([FIRST_ID])]);
    await page.goto('/checklist/');
    await expect(page.locator('#checklist-total')).toHaveText('1 of 139 done');
    await page.locator(`#tick-${second}`).check();
    await expect(page.locator('#checklist-total')).toHaveText('2 of 139 done');
    await expect(page.locator('#checklist-total')).toHaveAttribute('aria-live', 'polite');
  });

  // Review Focus 1: stored ticks that are not what the page wrote
  for (const bad of ['not json', '{"a":1}', '["no-such-row","no-such-row"]']) {
    test(`loads clean and writes a clean list when the stored ticks are ${bad}`, async ({ page }) => {
      const errors = collectErrors(page);
      await page.addInitScript(([key, value]) => localStorage.setItem(key, value), [STORAGE_KEY, bad]);

      await page.goto('/checklist/');
      await expect(page.locator('li[data-topic]')).toHaveCount(139);
      await expect(page.locator('li[data-topic] input:checked')).toHaveCount(0);
      await expect(page.locator('#checklist-total')).toHaveText('0 of 139 done');
      await expect(page.locator('#checklist-storage-note')).toBeHidden();

      await page.locator(`#tick-${FIRST_ID}`).check();
      expect(JSON.parse((await stored(page))!)).toEqual([FIRST_ID]);
      expect(errors).toEqual([]);
    });
  }

  test('drops ids that do not exist and a repeated id, and keeps the valid ones', async ({ page }) => {
    const second = FIRST_SECTION.topics[1].id;
    await page.addInitScript(
      ([key, value]) => localStorage.setItem(key, value),
      [STORAGE_KEY, JSON.stringify([FIRST_ID, 'no-such-row', FIRST_ID, 3, second])],
    );
    await page.goto('/checklist/');
    await expect(page.locator('li[data-topic] input:checked')).toHaveCount(2);
    await expect(page.locator('#checklist-total')).toHaveText('2 of 139 done');
    await page.locator(`#tick-${second}`).uncheck();
    expect(JSON.parse((await stored(page))!)).toEqual([FIRST_ID]);
  });

  // Review Focus 2: storage that throws, and JavaScript switched off
  test('when storage throws on read: all rows, the note shows, a tick still counts, no error', async ({ page }) => {
    const errors = collectErrors(page);
    await page.addInitScript(() => {
      Storage.prototype.getItem = () => {
        throw new Error('storage is blocked');
      };
    });
    await page.goto('/checklist/');
    await expect(page.locator('li[data-topic]')).toHaveCount(139);
    await expect(page.locator('#checklist-storage-note')).toBeVisible();
    await expect(page.locator('#checklist-storage-note')).toContainText('does not let this page save ticks');
    await page.locator(`#tick-${FIRST_ID}`).check();
    await expect(page.locator('#checklist-total')).toHaveText('1 of 139 done');
    expect(errors).toEqual([]);
  });

  test('when storage throws on write: all rows, the note shows after a tick, the tick still counts, no error', async ({ page }) => {
    const errors = collectErrors(page);
    await page.addInitScript(() => {
      Storage.prototype.setItem = () => {
        throw new Error('storage is full or blocked');
      };
    });
    await page.goto('/checklist/');
    await expect(page.locator('li[data-topic]')).toHaveCount(139);
    await expect(page.locator('#checklist-storage-note')).toBeHidden();
    await page.locator(`#tick-${FIRST_ID}`).check();
    await expect(page.locator('#checklist-total')).toHaveText('1 of 139 done');
    await expect(page.locator('#checklist-storage-note')).toBeVisible();
    expect(errors).toEqual([]);
  });

  test('with JavaScript off, all rows and all lesson links are still there', async ({ browser, page, baseURL }) => {
    await page.goto('/checklist/');
    const links = await page.locator('.where a').count();
    expect(links).toBeGreaterThan(0);

    const context = await browser.newContext({ javaScriptEnabled: false, baseURL });
    const plain = await context.newPage();
    await plain.goto('/checklist/');
    await expect(plain.locator('li[data-topic]')).toHaveCount(139);
    await expect(plain.locator('.where a')).toHaveCount(links);
    await expect(plain.locator('#checklist-total')).toHaveText('0 of 139 done');
    const warning = plain.locator('noscript p.checklist-note');
    await expect(warning).toBeVisible();
    await expect(warning).toHaveText('Ticks need JavaScript. Without it your ticks are not counted and not kept.');
    await context.close();
  });

  test('a lesson that is only planned is shown as words, never as a link', async ({ page }) => {
    await page.goto('/checklist/');
    const hrefs = await page.locator('.where a').evaluateAll((links) => links.map((a) => a.getAttribute('href') ?? ''));
    expect(hrefs.filter((href) => PLANNED.some((slug) => href === `/topics/${slug}/`))).toEqual([]);
  });

  test('a row with a link and a lesson that is still planned says "in part"; a fully linked row does not', async ({ page }) => {
    await page.goto('/checklist/');
    const topics = allChecklistTopics();
    const thin = topics.filter((topic) => topic.lessons.some((slug) => PLANNED.includes(slug)) && topic.lessons.some(isLink));
    expect(thin.length).toBeGreaterThan(0);
    for (const topic of thin) {
      await expect(page.locator(`li[data-topic="${topic.id}"] .where`), topic.id).toHaveText(/^in part: /);
    }
    const full = topics.filter((topic) => !topic.partly && !topic.lessons.some((slug) => PLANNED.includes(slug)) && topic.lessons.some(isLink));
    expect(full.length).toBeGreaterThan(0);
    for (const topic of full) {
      await expect(page.locator(`li[data-topic="${topic.id}"] .where`), topic.id).not.toContainText('in part');
    }
  });

  test('keyboard: Tab reaches the first box and Space ticks it', async ({ page }) => {
    await page.goto('/checklist/');
    const firstBox = (await page.locator('li[data-topic] input').first().getAttribute('id'))!;
    for (let step = 0; step < 40; step++) {
      await page.keyboard.press('Tab');
      if ((await page.evaluate(() => document.activeElement?.id)) === firstBox) break;
    }
    await expect(page.locator(`#${firstBox}`)).toBeFocused();
    await page.keyboard.press('Space');
    await expect(page.locator(`#${firstBox}`)).toBeChecked();
    await expect(page.locator('#checklist-total')).toHaveText('1 of 139 done');
  });

  for (const classroom of [false, true]) {
    test(`does not scroll sideways on a phone${classroom ? ' in classroom mode' : ''}`, async ({ page }) => {
      await page.setViewportSize({ width: 390, height: 844 });
      if (classroom) await page.addInitScript(() => localStorage.setItem('mleasy-classroom', 'on'));
      await page.goto('/checklist/');
      await expect(page.locator('html')).toHaveAttribute('data-classroom', classroom ? 'on' : 'off');
      const sideways = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
      expect(sideways).toBeLessThanOrEqual(0);
    });
  }

  test('every different link answers 200', async ({ page }) => {
    await page.goto('/checklist/');
    const hrefs = [...new Set(await page.locator('.where a').evaluateAll((links) => links.map((a) => a.getAttribute('href') ?? '')))];
    expect(hrefs.length).toBeGreaterThan(0);
    for (const href of hrefs) {
      const response = await page.request.get(href);
      expect(response.status(), href).toBe(200);
    }
  });

  test('the header link opens the page', async ({ page }) => {
    await page.goto('/');
    await page.locator('.header-links a', { hasText: 'Checklist' }).click();
    await expect(page).toHaveURL(/\/checklist\/$/);
    await expect(page.locator('h1')).toHaveText('Probability and statistics checklist');
  });

  test('filters narrow the shown rows cleanly, and Clear all ticks uses a two-step confirmation', async ({ page }) => {
    const second = FIRST_SECTION.topics[1].id;
    await page.goto('/checklist/');
    await expect(page.locator('#checklist-clear-ask')).toBeDisabled();

    await page.locator(`#tick-${FIRST_ID}`).check();
    await page.locator(`#tick-${second}`).check();
    await expect(page.locator('#checklist-total')).toHaveText('2 of 139 done');
    await expect(page.locator('#checklist-clear-ask')).toBeEnabled();

    await page.locator('#checklist-status').selectOption('done');
    await expect(page.locator('li[data-topic]:visible')).toHaveCount(2);
    await expect(page.locator('#checklist-filter-status')).toHaveText('Showing 2 of 139 topics');

    await page.locator('#checklist-reset-filters').click();
    await expect(page.locator('li[data-topic]:visible')).toHaveCount(139);

    await page.locator('#checklist-clear-ask').click();
    await expect(page.locator('#checklist-clear-prompt')).toHaveText('Clear all 2 ticks?');
    await page.locator('#checklist-clear-cancel').click();
    await expect(page.locator('#checklist-total')).toHaveText('2 of 139 done');

    await page.locator('#checklist-clear-ask').click();
    await page.locator('#checklist-clear-yes').click();
    await expect(page.locator('#checklist-total')).toHaveText('0 of 139 done');
    await expect(page.locator('li[data-topic] input:checked')).toHaveCount(0);
    expect(JSON.parse((await stored(page))!)).toEqual([]);
  });
});
