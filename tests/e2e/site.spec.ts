import { existsSync } from 'node:fs';
import { expect, test } from '@playwright/test';
import { SECTIONS, allTopics, comparedTopics } from '../../src/data/sections';
import { LESSONS, openPlayground } from './helpers';

// What is not about one lesson: checks of every lesson, the home page, the comparison pages, the footer and the security policy.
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

    test('does not scroll sideways on a phone in classroom mode, with every playground loaded', async ({ page }) => {
      await page.setViewportSize({ width: 390, height: 844 });
      await page.addInitScript(() => localStorage.setItem('mleasy-classroom', 'on'));
      await page.goto(url);
      await expect(page.locator('html')).toHaveAttribute('data-classroom', 'on');
      for (const playground of await page.locator('.playground').all()) {
        await playground.scrollIntoViewIfNeeded();
        await playground.locator('xpath=ancestor::astro-island[not(@ssr)]').waitFor();
      }
      const sideways = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
      expect(sideways).toBeLessThanOrEqual(0);
    });

    test('does not scroll sideways at 1024 × 768 in classroom mode', async ({ page }) => {
      await page.setViewportSize({ width: 1024, height: 768 });
      await page.addInitScript(() => localStorage.setItem('mleasy-classroom', 'on'));
      await page.goto(url);
      await expect(page.locator('html')).toHaveAttribute('data-classroom', 'on');
      for (const playground of await page.locator('.playground').all()) {
        await playground.scrollIntoViewIfNeeded();
        await playground.locator('xpath=ancestor::astro-island[not(@ssr)]').waitFor();
      }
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

test.describe('before the page scripts have run, on a phone', () => {
  test.use({ javaScriptEnabled: false, viewport: { width: 390, height: 844 } });

  for (const url of LESSONS) {
    test(`${url} does not scroll sideways and no graph layer sticks out of its box`, async ({ page }) => {
      await page.goto(url);
      const sideways = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
      expect(sideways).toBeLessThanOrEqual(0);

      const sticksOut = await page.locator('.plot2d-box').evaluateAll((boxes) =>
        boxes.some((box) => {
          const outer = box.getBoundingClientRect();
          return [...box.querySelectorAll('svg, canvas')].some((layer) => {
            const inner = layer.getBoundingClientRect();
            return inner.right > outer.right + 1 || inner.bottom > outer.bottom + 1;
          });
        }),
      );
      expect(sticksOut).toBe(false);
    });
  }
});

test.describe('the comparison pages', () => {
  test('/compare/ shows every compared topic of the site map exactly once, and every written lesson links to its page', async ({ page }) => {
    const errors: string[] = [];
    page.on('pageerror', (error) => errors.push(error.message));
    page.on('console', (message) => message.type() === 'error' && errors.push(message.text()));
    await page.goto('/compare/');
    await expect(page.locator('tr[data-slug]')).toHaveCount(comparedTopics().length);
    // the statistics lessons have no row: they are not compared with the machine learning methods
    await expect(page.locator('tr[data-slug^="probability/"]')).toHaveCount(0);
    for (const { slug } of comparedTopics()) {
      const row = page.locator(`tr[data-slug="${slug}"]`);
      await expect(row, slug).toHaveCount(1);
      if (existsSync(`src/content/topics/${slug}.mdx`)) {
        await expect(row.locator(`a[href="/topics/${slug}/"]`), slug).toHaveCount(1);
        await expect(row.locator('td li').first(), slug).not.toBeEmpty();
      } else {
        await expect(row, slug).toContainText('not written yet');
        await expect(row.locator('a'), slug).toHaveCount(0);
      }
    }
    expect(errors).toEqual([]);
    expect(await page.locator('main').innerText()).not.toMatch(/\bNaN\b|\bInfinity\b|\bundefined\b/);
  });

  test('a section page shows only its topics, and the filter links switch between the pages', async ({ page }) => {
    await page.goto('/compare/trees/');
    const trees = SECTIONS.find((s) => s.id === 'trees')!;
    await expect(page.locator('tr[data-slug]')).toHaveCount(trees.topics.length);
    const filter = page.getByRole('navigation', { name: 'Show one section' });
    await expect(filter.getByRole('link', { name: trees.title })).toHaveAttribute('aria-current', 'page');
    await filter.getByRole('link', { name: 'All sections' }).click();
    await expect(page).toHaveURL(/\/compare\/$/);
    await expect(page.locator('tr[data-slug]')).toHaveCount(comparedTopics().length);
  });

  test('on a phone the tables scroll inside their boxes, long text wraps, and the page never scrolls sideways', async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    for (const address of ['/compare/', '/compare/regression/']) {
      await page.goto(address);
      const table = page.locator('.compare-table').first();
      const normalWidth = await table.evaluate((el) => el.getBoundingClientRect().width);
      // an unusually long summary text, with a very long word in it
      await page.locator('tr[data-slug] td li').first().evaluate((li) => {
        li.textContent = 'An unusually long sentence. '.repeat(30) + 'Averyveryverylongwordwithnospaces'.repeat(6) + '.';
      });
      const sideways = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
      expect(sideways, address).toBeLessThanOrEqual(0);
      const box = page.locator('.table-scroll').first();
      expect(await box.evaluate((el) => getComputedStyle(el).overflowX), address).toBe('auto');
      expect(await box.evaluate((el) => el.scrollWidth > el.clientWidth), address).toBe(true);
      // the long text wraps inside its cell: the table does not get wider, and nothing sticks out of the cell
      expect(await table.evaluate((el) => el.getBoundingClientRect().width), address).toBe(normalWidth);
      const cell = page.locator('tr[data-slug] td').first();
      expect(await cell.evaluate((el) => el.scrollWidth <= el.clientWidth), address).toBe(true);
    }
  });

  test('the site header links to the comparison', async ({ page }) => {
    await page.goto('/');
    await page.getByRole('navigation', { name: 'Site' }).getByRole('link', { name: 'Compare' }).click();
    await expect(page).toHaveURL(/\/compare\/$/);
    await expect(page.getByRole('heading', { level: 1 })).toHaveText('Compare the algorithms');
  });
});

test.describe('all lessons are written', () => {
  test('the home page links every lesson and shows no "soon" badge', async ({ page }) => {
    await page.goto('/');
    await expect(page.locator('.section-grid a[href^="/topics/"]')).toHaveCount(allTopics().length);
    await expect(page.locator('.soon')).toHaveCount(0);
    await expect(page.locator('main')).not.toContainText('not written yet');
  });
});

test.describe('footer and security policy', () => {
  for (const url of ['/', '/topics/regression/linear-regression/', '/compare/', '/glossary/']) {
    test(`${url} names the author in the footer and carries a content security policy`, async ({ page }) => {
      await page.goto(url);
      await expect(page.locator('footer.site-footer')).toHaveText('This project is developed by Trishit Pal for learning purposes only.');

      const policy = (await page.locator('meta[http-equiv="content-security-policy"]').getAttribute('content')) ?? '';
      const directive = (name: string) => policy.split(';').map((part) => part.trim()).find((part) => part.startsWith(`${name} `)) ?? '';
      expect(directive('default-src')).toBe("default-src 'self'");
      expect(directive('object-src')).toBe("object-src 'none'");
      expect(directive('base-uri')).toBe("base-uri 'self'");
      expect(directive('form-action')).toBe("form-action 'none'");
      expect(directive('script-src')).toContain("'self'");
      expect(directive('script-src')).not.toContain("'unsafe-inline'");
      expect(directive('script-src')).not.toMatch(/https?:|\*/);
      expect(await page.locator('meta[name="referrer"]').getAttribute('content')).toBe('no-referrer');
    });
  }

  test('the policy stops a script that is added to the page, and the page\'s own scripts still run', async ({ page }) => {
    const blocked: string[] = [];
    page.on('console', (message) => message.text().includes('Content Security Policy') && blocked.push(message.text()));
    await page.goto('/');
    // the page's own first script set the theme
    expect(await page.evaluate(() => document.documentElement.dataset.theme)).toMatch(/^(light|dark)$/);
    await page.getByRole('button', { name: 'Dark theme' }).click();
    expect(await page.evaluate(() => document.documentElement.dataset.theme)).toBe('dark');
    expect(blocked).toEqual([]);

    await page.evaluate(() => {
      const script = document.createElement('script');
      script.textContent = 'window.addedByAStranger = true';
      document.body.appendChild(script);
    });
    expect(await page.evaluate(() => 'addedByAStranger' in window)).toBe(false);
    expect(blocked).toHaveLength(1);
  });

  test('the 3D graph still loads under the policy', async ({ page }) => {
    const errors: string[] = [];
    page.on('console', (message) => message.type() === 'error' && errors.push(message.text()));
    page.on('pageerror', (error) => errors.push(error.message));
    await page.goto('/topics/regression/linear-regression/');
    const surface = page.locator('.surface3d').first();
    await surface.scrollIntoViewIfNeeded();
    await expect(surface.locator('canvas').first()).toBeVisible({ timeout: 20000 });
    await page.waitForTimeout(500);
    expect(errors).toEqual([]);
  });
});

test.describe('without service workers', () => {
  // service workers are blocked for this suite (playwright.config.ts), as in a browser that has none
  test('the page shows no offline message, takes no space for it, and logs no error', async ({ page }) => {
    const errors: string[] = [];
    page.on('console', (message) => message.type() === 'error' && errors.push(message.text()));
    page.on('pageerror', (error) => errors.push(error.message));
    await page.goto('/');
    const status = page.locator('.offline-status');
    await expect(status).toHaveCount(1);
    await expect(status).toHaveAttribute('role', 'status');
    await page.waitForTimeout(1000);
    await expect(status).toBeEmpty();
    expect((await status.boundingBox())?.height ?? 0).toBe(0);
    expect(errors).toEqual([]);
  });

  // The block above makes register() answer with nothing. These two are what a real browser can do.
  test('a browser with no service worker at all: the page works, shows no message and logs no error', async ({ page }) => {
    const errors: string[] = [];
    page.on('console', (message) => message.type() === 'error' && errors.push(message.text()));
    page.on('pageerror', (error) => errors.push(error.message));
    await page.addInitScript(() => delete (Navigator.prototype as { serviceWorker?: unknown }).serviceWorker);
    await page.goto('/');
    expect(await page.evaluate(() => 'serviceWorker' in navigator)).toBe(false);
    await expect(page.locator('h1').first()).toBeVisible();
    await page.waitForTimeout(1000);
    await expect(page.locator('.offline-status')).toBeEmpty();
    expect(errors).toEqual([]);
  });

  test('saving refused (register fails, as when storage is blocked): the page works, shows no message and logs no error', async ({ page }) => {
    const errors: string[] = [];
    page.on('console', (message) => message.type() === 'error' && errors.push(message.text()));
    page.on('pageerror', (error) => errors.push(error.message));
    await page.addInitScript(() => {
      ServiceWorkerContainer.prototype.register = () => {
        (window as unknown as { registerFailed?: boolean }).registerFailed = true;
        return Promise.reject(new DOMException('Storage is blocked.', 'SecurityError'));
      };
    });
    await page.goto('/');
    await expect(page.locator('h1').first()).toBeVisible();
    await expect.poll(() => page.evaluate(() => (window as unknown as { registerFailed?: boolean }).registerFailed)).toBe(true);
    await page.waitForTimeout(1000);
    await expect(page.locator('.offline-status')).toBeEmpty();
    expect(errors).toEqual([]);
  });
});

test.describe('unknown address (404 page)', () => {
  test('an unknown route serves the custom 404 page with status 404, CSP, home link and no sideways scroll on a phone', async ({ page }) => {
    const errors: string[] = [];
    page.on('console', (message) => message.type() === 'error' && errors.push(message.text()));
    page.on('pageerror', (error) => errors.push(error.message));
    await page.setViewportSize({ width: 390, height: 844 });

    const response = await page.goto('/topics/no-such-page/');
    expect(response?.status()).toBe(404);
    await expect(page.locator('h1')).toHaveText('Page not found');
    await expect(page.getByRole('link', { name: 'Go to the home page' })).toHaveAttribute('href', '/');
    await expect(page.locator('meta[http-equiv="content-security-policy"]')).toHaveCount(1);
    await expect(page.locator('meta[name="robots"][content="noindex"]')).toHaveCount(1);
    const sideways = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
    expect(sideways).toBeLessThanOrEqual(0);
    // Chromium logs the 404 resource status itself ("404 (Not Found)" on HTTP/1.1 or "404 ()" on HTTP/2); nothing else may fail.
    expect(errors).toHaveLength(1);
    expect(errors[0]).toMatch(/^Failed to load resource: the server responded with a status of 404\b/);
  });
});

test.describe('sources and provenance page', () => {
  test('/sources/ is linked in the site header and renders dataset origins, pinned libraries and references with zero sideways scroll on a phone', async ({ page }) => {
    const errors: string[] = [];
    page.on('console', (message) => message.type() === 'error' && errors.push(message.text()));
    page.on('pageerror', (error) => errors.push(error.message));
    await page.setViewportSize({ width: 390, height: 844 });

    await page.goto('/');
    const sourcesLink = page.getByRole('navigation', { name: 'Site' }).getByRole('link', { name: 'Sources' });
    await sourcesLink.click();
    await expect(page).toHaveURL(/\/sources\/$/);
    await expect(sourcesLink).toHaveAttribute('aria-current', 'page');
    await expect(page.locator('h1')).toHaveText('Sources, datasets and verification');
    await expect(page.getByText('scikit-learn==1.8.0', { exact: true })).toBeVisible();
    await expect(page.getByText('Handwritten digits 0 to 5')).toBeVisible();
    const sideways = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
    expect(sideways).toBeLessThanOrEqual(0);
    expect(errors).toEqual([]);
  });
});

test.describe('site search and glossary backlinks', () => {
  test('Ctrl+K opens the search dialog, matches math and lesson queries, and navigates on Enter', async ({ page }) => {
    const errors: string[] = [];
    page.on('console', (message) => message.type() === 'error' && errors.push(message.text()));
    page.on('pageerror', (error) => errors.push(error.message));

    await page.goto('/');
    await page.keyboard.press('Control+k');
    const dialog = page.locator('#site-search');
    await expect(dialog).toBeVisible();

    const input = dialog.locator('#site-search-input');
    await expect(input).toBeFocused();
    await input.fill('r2');
    await expect(dialog.locator('.search-item').first()).toContainText('R²');

    await input.fill('k-means');
    await expect(dialog.locator('.search-item').first()).toContainText(/k-means/i);
    await input.press('Enter');
    await expect(page).toHaveURL(/\/topics\/unsupervised\/k-means\/$/);
    expect(errors).toEqual([]);
  });

  test('/glossary/ filters terms live and links back to the lessons that use each term', async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto('/glossary/');
    await expect(page.locator('#glossary-filter')).toBeVisible();
    await page.locator('#glossary-filter').fill('perplexity');
    await expect(page.locator('.glossary-item:visible')).toHaveCount(1);
    const usedInLink = page.locator('.glossary-item:visible .glossary-used a', { hasText: 't-SNE and UMAP' });
    await expect(usedInLink).toHaveAttribute('href', '/topics/unsupervised/tsne-umap/');
    const sideways = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
    expect(sideways).toBeLessThanOrEqual(0);
  });
});
