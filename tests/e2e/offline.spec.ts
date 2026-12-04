import { readdirSync, readFileSync } from 'node:fs';
import { createServer, type Server } from 'node:http';
import type { AddressInfo } from 'node:net';
import { join, relative } from 'node:path';
import { fileURLToPath } from 'node:url';
import { expect, test, type BrowserContext, type ConsoleMessage, type Page } from '@playwright/test';
import { urlsOf } from '../../src/offline/fileList';
import { removalWorkerSource } from '../../src/offline/serviceWorkerSource';
import { LESSONS, clickInGraph, openPlayground } from './helpers';

// The site saved in the browser by its service worker, then used with no internet.
// The rest of the suite blocks service workers (playwright.config.ts); these tests switch them on.
test.use({ serviceWorkers: 'allow' });
test.describe.configure({ timeout: 120_000 });

const SAVED = 'Saved for offline. This site now works without internet on this device.';
const NEW_VERSION = 'New version available.';
const SAVE_TIME = { timeout: 60_000 }; // the whole site is about 15 MB raw (~3.1 MB Brotli) across ~215 files
const LOAD_3D = { timeout: 20_000 };

/** Collects console errors and every message about the content security policy, from every page of a context. */
function watchConsole(context: BrowserContext) {
  const problems: string[] = [];
  const note = (message: ConsoleMessage) => {
    if (message.type() === 'error' || message.text().includes('Content Security Policy')) problems.push(message.text());
  };
  context.on('console', note);
  context.on('weberror', (error) => problems.push(error.error().message));
  return problems;
}

/**
 * Before any page script runs: counts the loads of this tab (kept across reloads in sessionStorage), and writes down
 * whether the page was controlled by a worker when the status message first got its text.
 */
async function recordLoads(context: BrowserContext) {
  await context.addInitScript(() => {
    if (!location.protocol.startsWith('http')) return; // a new tab starts on about:blank, which has no storage
    const loads = Number(sessionStorage.getItem('loads') ?? '0') + 1;
    sessionStorage.setItem('loads', String(loads));
    const log = window as unknown as { controlledWhenShown?: boolean };
    new MutationObserver((_, observer) => {
      const status = document.querySelector('.offline-status');
      if (!status?.textContent) return;
      log.controlledWhenShown = navigator.serviceWorker.controller !== null;
      observer.disconnect();
    }).observe(document, { subtree: true, childList: true, characterData: true });
  });
}

const loadsOf = (page: Page) => page.evaluate(() => Number(sessionStorage.getItem('loads')));
const cacheNames = (page: Page) => page.evaluate(() => caches.keys());

/** The cache name and the list of addresses written into the text of a built sw.js. */
const listIn = (text: string) => ({
  cache: /const CACHE = '(mleasy-[^']+)'/.exec(text)![1],
  urls: JSON.parse(/const URLS = (\[[\s\S]*?\]);/.exec(text)![1]) as string[],
});
const workerList = async (page: Page) => listIn(await page.evaluate(() => fetch('/sw.js').then((r) => r.text())));

/** The browser itself says it has no internet, so the test does not pass by reaching the server. */
const expectOffline = async (page: Page) => expect(await page.evaluate(() => navigator.onLine)).toBe(false);
const positionOf = (page: Page) => page.locator('.offline-status').evaluate((el) => getComputedStyle(el).position);

test.describe.serial('saved on the first visit, then used with no internet', () => {
  // One browser context for the whole walk: saving the site takes a few seconds, so it is done once.
  let context: BrowserContext;
  let page: Page;
  let problems: string[];

  test.beforeAll(async ({ browser }) => {
    context = await browser.newContext({ baseURL: test.info().project.use.baseURL, serviceWorkers: 'allow' });
    problems = watchConsole(context);
    await recordLoads(context);
    page = await context.newPage();
  });

  test.afterAll(async () => {
    await context.close();
  });

  test('the first visit says "Saved for offline" once the worker controls the page and every file is saved; no tab reloads', async () => {
    const second = await context.newPage(); // a second tab, open while the site is being saved
    await Promise.all([page.goto('/'), second.goto('/glossary/')]);

    for (const tab of [page, second]) {
      await expect(tab.locator('.offline-status')).toHaveText(SAVED, SAVE_TIME);
      expect(await tab.evaluate(() => (window as unknown as { controlledWhenShown?: boolean }).controlledWhenShown)).toBe(true);
      expect(await loadsOf(tab)).toBe(1); // the first take-over does not reload the page
    }
    // the real Cache.addAll saved every address of the list, and cache.match finds them by their path
    const { cache, urls } = await workerList(page);
    expect(urls.length).toBeGreaterThan(200);
    expect(await cacheNames(page)).toEqual([cache]);
    const found = await page.evaluate(
      async ({ cache, urls }) => {
        const saved = await caches.open(cache);
        return (await Promise.all(urls.map((url) => saved.match(url)))).filter(Boolean).length;
      },
      { cache, urls },
    );
    expect(found).toBe(urls.length);

    // a hard reload (Ctrl+Shift+R) skips the worker: the page is not controlled, so it does not claim to be saved
    const cdp = await context.newCDPSession(second);
    await Promise.all([second.waitForEvent('load'), cdp.send('Page.reload', { ignoreCache: true })]);
    expect(await second.evaluate(() => navigator.serviceWorker.controller)).toBeNull();
    await second.evaluate(() => navigator.serviceWorker.ready);
    await second.waitForTimeout(1000);
    await expect(second.locator('.offline-status')).toBeEmpty();
    await second.close();
    expect(problems).toEqual([]);
  });

  test('with no internet, every lesson, the glossary and the comparison pages open', async () => {
    await context.setOffline(true);
    await expectOffline(page);
    for (const url of [...LESSONS, '/', '/glossary/', '/compare/', '/compare/regression/', '/checklist/', '/sources/']) {
      const response = await page.goto(url);
      expect(response?.status(), url).toBe(200);
      await expect(page.locator('h1').first(), url).toBeVisible();
    }
    expect(problems).toEqual([]);
  });

  test('with no internet, a page still says "Saved for offline" (the worker answers), with no console error', async () => {
    await expectOffline(page);
    await page.goto('/topics/trees/decision-tree/');
    await expect(page.locator('.offline-status')).toHaveText(SAVED);
    await page.keyboard.press('Control+k');
    await page.locator('#site-search-input').fill('decision tree');
    await expect(page.locator('#site-search .search-item').first()).toContainText('Decision tree');
    await page.keyboard.press('Escape');
    expect(problems).toEqual([]); // no ERR_FAILED line from reading anything that is not saved
  });

  test('with no internet, a playground works, its lazy files load, and the 3D graph is drawn', async () => {
    await expectOffline(page);
    const playground = await openPlayground(page, '/topics/regression/linear-regression/');
    await expect(playground.locator('.plot-point')).toHaveCount(30);
    await clickInGraph(page, playground, 0.1, 0.1); // empty graph space: adds a point
    await expect(playground.locator('.plot-point')).toHaveCount(31);

    const graph = page.locator('.surface3d').first();
    await graph.evaluate((el) => el.scrollIntoView({ block: 'center', behavior: 'instant' }));
    await expect(graph.locator('canvas')).toHaveCount(1, LOAD_3D); // the 1.7 MB 3D library comes from the saved copy
    expect(problems).toEqual([]);
  });

  test('with no internet, a lesson address without its slash ends at the slash address, and a query string is ignored', async () => {
    await expectOffline(page);
    await page.goto('/topics/regression/linear-regression');
    await expect(page).toHaveURL(/\/topics\/regression\/linear-regression\/$/);
    await expect(page.locator('h1')).toBeVisible();

    const response = await page.goto('/topics/regression/linear-regression/?x=1');
    expect(response?.status()).toBe(200);
    await expect(page.locator('h1')).toBeVisible();
    expect(problems).toEqual([]);
  });

  test('with no internet, the download table answers, and a file that is not saved fails as a network error', async () => {
    await expectOffline(page);
    await page.goto('/topics/wrap-up/full-project/');
    const csv = await page.evaluate(async () => {
      const response = await fetch('/downloads/customers.csv');
      return { status: response.status, firstLine: (await response.text()).split('\n')[0] };
    });
    expect(csv.status).toBe(200);
    expect(csv.firstLine).toContain(',');

    const missing = await page.evaluate(() => fetch('/no-such-file.js').then((r) => `answered ${r.status} ${r.headers.get('Content-Type')}`, (e: Error) => e.name));
    expect(missing).toBe('TypeError');
  });

  test('with no internet, an address that is not saved shows a plain page that says so and links home', async () => {
    await expectOffline(page);
    const before = problems.length;
    const response = await page.goto('/topics/no-such-lesson/');
    expect(response?.status()).toBe(404);
    await expect(page.getByText('You are offline, and this page is not saved.')).toBeVisible();
    await expect(page.getByRole('link', { name: 'Go to the home page' })).toHaveAttribute('href', '/');
    // Chromium itself notes the 404 status of the page, as for any 404 page; nothing else may appear
    expect(problems.slice(before)).toEqual(['Failed to load resource: the server responded with a status of 404 ()']);

    await page.getByRole('link', { name: 'Go to the home page' }).click();
    await expect(page.locator('.offline-status')).toBeAttached();
    await context.setOffline(false);
  });
});

test('on a phone, the first "Saved" is a bar at the bottom of the window that does not hide the footer; later loads show it quietly above the footer', async ({ browser }) => {
  const context = await browser.newContext({ baseURL: test.info().project.use.baseURL, serviceWorkers: 'allow', viewport: { width: 390, height: 844 } });
  try {
    const problems = watchConsole(context);
    const page = await context.newPage();
    const status = page.locator('.offline-status');
    await page.goto('/topics/regression/linear-regression/'); // a long lesson; the page is not scrolled
    await expect(status).toHaveText(SAVED, SAVE_TIME);
    await expect(status).toBeInViewport();
    await expect(status).not.toHaveAttribute('aria-live'); // news: screen readers read it

    // at the end of the page the bar does not cover the footer
    await page.evaluate(() => window.scrollTo({ top: document.documentElement.scrollHeight, behavior: 'instant' }));
    const footer = page.locator('.site-footer');
    await expect(footer).toBeInViewport();
    const [footerBox, barBox] = [(await footer.boundingBox())!, (await status.boundingBox())!];
    expect(footerBox.y + footerBox.height).toBeLessThanOrEqual(barBox.y + 1);

    // a later load: the page was saved before it opened, so the message is routine
    await page.reload();
    await expect(status).toHaveText(SAVED);
    await expect(status).toHaveAttribute('aria-live', 'off');
    expect(await positionOf(page)).not.toBe('fixed');
    expect(problems).toEqual([]);
  } finally {
    await context.close();
  }
});

test('the list inside dist/sw.js is exactly the files of dist/, without sw.js, _headers, 404.html, robots.txt or sitemap.xml', () => {
  const dist = fileURLToPath(new URL('../../dist/', import.meta.url));
  const files = readdirSync(dist, { recursive: true, withFileTypes: true })
    .filter((entry) => entry.isFile())
    .map((entry) => relative(dist, join(entry.parentPath, entry.name)).replaceAll('\\', '/'));
  expect(files).toEqual(expect.arrayContaining(['sw.js', '_headers', '404.html', 'robots.txt', 'index.html']));
  const { urls } = listIn(readFileSync(join(dist, 'sw.js'), 'utf8'));
  expect(urls).toEqual(urlsOf(files));
  expect(urls).toContain('/');
  expect(urls).toContain('/sources/');
  expect(urls).toContain('/search-index.json');
  expect(urls).not.toContain('/404.html');
  expect(urls).not.toContain('/robots.txt');
  expect(urls).not.toContain('/sitemap.xml');
});

test.describe('when a file cannot be saved, the page does not claim it', () => {
  for (const [how, answer] of [
    ['is cut off', 'abort'],
    ['is missing (404)', '404'],
    ['is redirected (302)', 'redirect'],
  ] as const) {
    test(`one file that ${how}: no "Saved" message, and the next visit saves the site`, async ({ page, context }) => {
      const problems = watchConsole(context);
      // context.route also sees the requests the worker makes (page.route does not)
      let failed!: () => void;
      const wasRequested = new Promise<void>((resolve) => (failed = resolve));
      await context.route('**/fallback/surface-bowl.png', async (route) => {
        failed();
        if (answer === 'abort') return route.abort();
        if (answer === 'redirect') return route.fulfill({ status: 302, headers: { location: '/' } });
        return route.fulfill({ status: 404, body: 'not found' });
      });

      await page.goto('/');
      await wasRequested;
      // the saving failed: the browser drops the new worker, and no worker is left
      await expect
        .poll(() => page.evaluate(async () => (await navigator.serviceWorker.getRegistration())?.active?.state ?? 'none'), SAVE_TIME)
        .toBe('none');
      await expect
        .poll(() => page.evaluate(async () => Boolean((await navigator.serviceWorker.getRegistration())?.installing)), SAVE_TIME)
        .toBe(false);
      await page.waitForTimeout(1000);
      await expect(page.locator('.offline-status')).toBeEmpty();
      expect(await page.evaluate(() => navigator.serviceWorker.controller)).toBeNull();

      await context.unrouteAll();
      await page.reload();
      await expect(page.locator('.offline-status')).toHaveText(SAVED, SAVE_TIME);

      // a saved file that is lost later (the browser freed some space): the page no longer claims it
      const { cache } = await workerList(page);
      expect(await page.evaluate(async (name) => (await caches.open(name)).delete('/fallback/surface-bowl.png'), cache)).toBe(true);
      await page.reload();
      await page.evaluate(() => navigator.serviceWorker.ready);
      await page.waitForTimeout(1000);
      await expect(page.locator('.offline-status')).toBeEmpty();
      expect(problems).toEqual([]);
    });
  }
});

const DEV_PAGE = '<!doctype html><html lang="en"><meta charset="utf-8"><title>Edited</title><h1>The page being edited</h1></html>';

/**
 * A copy of the site on another port that forwards every request to the preview server, except that the version in
 * sw.js can be changed. The browser checks for a new worker from its own process, where Playwright's routes do not
 * reach (see the Task 10 report), so a newer version must come from a real server.
 * With `dev` set it acts like the developer server at the same address: /sw.js is the removal worker, every page is new.
 */
async function startCopyOfSite(site: string) {
  const state = {
    version: '',
    dev: false,
    /** One address whose answer waits: `seen` is called when it is asked for, the answer is sent when `until` ends. */
    hold: null as null | { path: string; seen: () => void; until: Promise<void> },
  };
  const server: Server = createServer(async (request, response) => {
    try {
      if (state.hold && request.url === state.hold.path) {
        state.hold.seen();
        await state.hold.until;
      }
      if (state.dev && request.url === '/sw.js') {
        response.writeHead(200, { 'content-type': 'text/javascript', 'cache-control': 'no-cache' }).end(removalWorkerSource());
        return;
      }
      if (state.dev) {
        response.writeHead(200, { 'content-type': 'text/html; charset=utf-8' }).end(DEV_PAGE);
        return;
      }
      const upstream = await fetch(site + request.url, { redirect: 'manual' });
      let body = Buffer.from(await upstream.arrayBuffer());
      if (request.url === '/sw.js' && state.version) body = Buffer.from(body.toString().replace(/mleasy-[0-9a-f]+/, `mleasy-${state.version}`));
      const headers: Record<string, string> = {};
      for (const name of ['content-type', 'location']) {
        const value = upstream.headers.get(name);
        if (value) headers[name] = value;
      }
      response.writeHead(upstream.status, headers).end(body);
    } catch {
      response.writeHead(502).end();
    }
  });
  await new Promise<void>((resolve) => server.listen(0, 'localhost', resolve));
  const origin = `http://localhost:${(server.address() as AddressInfo).port}`;
  return { origin, state, close: () => new Promise<void>((resolve) => server.close(() => resolve())) };
}

test('a newer version: every open tab, and a tab opened while it waits, says so; Reload in one tab switches every tab once, and only the new copy remains', async ({ browser }) => {
  const copy = await startCopyOfSite(test.info().project.use.baseURL!);
  const context = await browser.newContext({ baseURL: copy.origin, serviceWorkers: 'allow' });
  try {
    const problems = watchConsole(context);
    await recordLoads(context);
    const [first, second] = [await context.newPage(), await context.newPage()];
    await first.goto('/');
    await expect(first.locator('.offline-status')).toHaveText(SAVED, SAVE_TIME);
    await second.goto('/topics/regression/linear-regression/');
    await expect(second.locator('.offline-status')).toHaveText(SAVED);
    const oldCache = (await workerList(first)).cache;

    copy.state.version = 'test2';
    await first.evaluate(async () => (await navigator.serviceWorker.getRegistration())!.update());

    for (const tab of [first, second]) {
      await expect(tab.locator('.offline-status')).toContainText(NEW_VERSION, SAVE_TIME);
      await expect(tab.locator('.offline-status').getByRole('button', { name: 'Reload' })).toBeVisible();
      await expect(tab.locator('.offline-status')).toBeInViewport(); // the pages were not scrolled
    }
    expect(await cacheNames(first)).toEqual(expect.arrayContaining([oldCache, 'mleasy-test2'])); // the old copy still serves the tabs

    // a tab opened later, while the new worker is already waiting (a learner who comes back the next day)
    const third = await context.newPage();
    await third.goto('/glossary/');
    await expect(third.locator('.offline-status')).toContainText(NEW_VERSION);
    await expect(third.locator('.offline-status').getByRole('button', { name: 'Reload' })).toBeVisible();
    await expect(third.locator('.offline-status')).toBeInViewport();

    await first.locator('.offline-status').getByRole('button', { name: 'Reload' }).click();

    for (const tab of [first, second, third]) {
      await expect(tab.locator('.offline-status')).toHaveText(SAVED, SAVE_TIME);
      expect(await tab.evaluate(() => navigator.serviceWorker.controller?.scriptURL)).toMatch(/\/sw\.js$/);
    }
    expect(await cacheNames(first)).toEqual(['mleasy-test2']);
    await first.waitForTimeout(2000); // time for a loop to show itself
    expect(await loadsOf(first)).toBe(2); // exactly one reload each: the one tab by its button, the other by itself
    expect(await loadsOf(second)).toBe(2);
    expect(await loadsOf(third)).toBe(2);
    expect(problems).toEqual([]);
  } finally {
    await context.close();
    await copy.close();
  }
});

test('a page opened while a new version is being saved says "Saved" at once, quietly, and "New version available" when the saving ends', async ({ browser }) => {
  const copy = await startCopyOfSite(test.info().project.use.baseURL!);
  const context = await browser.newContext({ baseURL: copy.origin, serviceWorkers: 'allow' });
  let release = () => {};
  try {
    const problems = watchConsole(context);
    const first = await context.newPage();
    await first.goto('/');
    await expect(first.locator('.offline-status')).toHaveText(SAVED, SAVE_TIME);

    // a new version, and the server holds back one of its files until the test lets it go
    let seen!: () => void;
    const asked = new Promise<void>((resolve) => (seen = resolve));
    const until = new Promise<void>((resolve) => (release = resolve));
    copy.state.hold = { path: '/fallback/surface-bowl.png', seen, until };
    copy.state.version = 'test3';
    await first.evaluate(() => void navigator.serviceWorker.getRegistration().then((r) => r?.update()).catch(() => {}));
    await asked; // the new worker is saving, and waits for the held file

    const second = await context.newPage();
    await second.goto('/topics/regression/linear-regression/');
    const status = second.locator('.offline-status');
    await expect(status).toHaveText(SAVED); // the old copy is complete; the held file has not been sent
    await expect(status).toHaveAttribute('aria-live', 'off');
    expect(await positionOf(second)).not.toBe('fixed');

    release();
    await expect(status).toContainText(NEW_VERSION, SAVE_TIME);
    await expect(status).toBeInViewport();
    expect(problems).toEqual([]);
  } finally {
    release();
    await context.close();
    await copy.close();
  }
});

test('the developer server at the same address removes the worker a preview left behind, and its own pages show', async ({ browser }) => {
  const copy = await startCopyOfSite(test.info().project.use.baseURL!);
  const context = await browser.newContext({ baseURL: copy.origin, serviceWorkers: 'allow' });
  try {
    const problems = watchConsole(context);
    const page = await context.newPage();
    await page.goto('/topics/regression/linear-regression/');
    await expect(page.locator('.offline-status')).toHaveText(SAVED, SAVE_TIME);

    copy.state.dev = true; // the preview stops; the developer server starts at the same address
    await page.reload(); // the old worker answers from its copy, and the browser checks /sw.js again

    await expect(page.locator('h1')).toHaveText('The page being edited', SAVE_TIME);
    expect(await page.evaluate(async () => Boolean(await navigator.serviceWorker.getRegistration()))).toBe(false);
    expect(await page.evaluate(() => navigator.serviceWorker.controller)).toBeNull();
    expect((await cacheNames(page)).filter((name) => name.startsWith('mleasy-'))).toEqual([]);
    await page.reload();
    await expect(page.locator('h1')).toHaveText('The page being edited');
    expect(problems).toEqual([]);
  } finally {
    await context.close();
    await copy.close();
  }
});
