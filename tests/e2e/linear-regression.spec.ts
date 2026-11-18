import { expect, test, type Locator, type Page } from '@playwright/test';

const TOPIC = '/topics/regression/linear-regression/';
const BLOW_UP = 'The steps got too big and the model blew up. Try a smaller learning rate.';

/** Opens the lesson and waits until the playground is live (not just its server-made HTML). */
async function openPlayground(page: Page): Promise<Locator> {
  await page.goto(TOPIC);
  const playground = page.locator('.playground');
  await playground.scrollIntoViewIfNeeded();
  await page.waitForSelector('astro-island[component-url*="LinearRegression"]:not([ssr])');
  // The playground is taller than the screen. Put the 2D graph in the middle, clear of the fixed page header.
  await playground.locator('.plot2d-box').evaluate((el) => el.scrollIntoView({ block: 'center', behavior: 'instant' }));
  return playground;
}

async function box(locator: Locator) {
  const result = await locator.boundingBox();
  if (!result) throw new Error('element is not visible');
  return result;
}

function csv(name: string, text: string) {
  return { name, mimeType: 'text/csv', buffer: Buffer.from(text) };
}

test('the whole page loads with no errors and nothing from another server', async ({ page }) => {
  const errors: string[] = [];
  const outside: string[] = [];
  page.on('console', (message) => message.type() === 'error' && errors.push(message.text()));
  page.on('pageerror', (error) => errors.push(error.message));
  page.on('request', (request) => {
    const url = new URL(request.url());
    if (url.protocol.startsWith('http') && url.hostname !== 'localhost') outside.push(request.url());
  });

  const playground = await openPlayground(page);
  await playground.locator('.surface3d').scrollIntoViewIfNeeded();
  await expect(playground.locator('.surface3d-plot canvas').first()).toBeVisible({ timeout: 20_000 }); // 3D library loaded
  await page.locator('.pager').scrollIntoViewIfNeeded();

  expect(errors).toEqual([]);
  expect(outside).toEqual([]);
});

test('a learning rate that is too big shows the warning and never prints NaN or Infinity', async ({ page }) => {
  const playground = await openPlayground(page);
  await playground.locator('#lr-slider-input').fill('0.15');

  await expect(playground.locator('.playground-message')).toHaveText(BLOW_UP);
  await expect(playground).not.toContainText('NaN');
  await expect(playground).not.toContainText('Infinity');
});

test('the smallest learning rate and a single step still give real numbers', async ({ page }) => {
  const playground = await openPlayground(page);
  await playground.locator('#lr-slider-input').fill('0.001');
  await playground.locator('#steps-slider-input').fill('1');

  await expect(playground.locator('.playback-label')).toHaveText(/^Step 1 of 1 · slope w = [-\d.e]+ · intercept b = [-\d.e]+ · loss = [\d.e+]+$/);
  await expect(playground.locator('.playground-message')).toBeHidden();
});

test('clicking the graph adds a point', async ({ page }) => {
  const playground = await openPlayground(page);
  const points = playground.locator('.plot-point');
  await expect(points).toHaveCount(30);

  const frame = await box(playground.locator('.plot-frame'));
  await page.mouse.click(frame.x + 30, frame.y + 30); // top-left corner of the graph, away from the dots

  await expect(points).toHaveCount(31);
  await expect(playground.locator('.plot-point--added')).toHaveCount(1);
});

test('a point dragged far outside the graph stays inside the axes (Review Focus 2)', async ({ page }) => {
  const playground = await openPlayground(page);
  const point = playground.locator('.plot-point').first();
  const start = await box(point.locator('.plot-mark'));

  await page.mouse.move(start.x + start.width / 2, start.y + start.height / 2);
  await page.mouse.down();
  await page.mouse.move(start.x + 300, start.y - 200, { steps: 5 });
  await page.mouse.move(5000, -5000, { steps: 5 }); // far past the top-right corner, outside the window
  await page.mouse.up();

  const frame = await box(playground.locator('.plot-frame'));
  const end = await box(point.locator('.plot-mark'));
  const centre = { x: end.x + end.width / 2, y: end.y + end.height / 2 };
  expect(centre.x).toBeGreaterThanOrEqual(frame.x - 1);
  expect(centre.x).toBeLessThanOrEqual(frame.x + frame.width + 1);
  expect(centre.y).toBeGreaterThanOrEqual(frame.y - 1);
  expect(centre.y).toBeLessThanOrEqual(frame.y + frame.height + 1);
  expect(centre.x).toBeGreaterThan(start.x + 100); // and it really moved
});

test('playback steps back and jumps to the end with the keyboard', async ({ page }) => {
  const playground = await openPlayground(page);
  const label = playground.locator('.playback-label');
  await expect(label).toContainText('Step 200 of 200');

  await playground.getByRole('button', { name: 'Back' }).click();
  await expect(label).toContainText('Step 199 of 200');

  await page.keyboard.press('End');
  await expect(label).toContainText('Step 200 of 200');

  await playground.getByRole('button', { name: 'First' }).click();
  await expect(label).toContainText('Step 0 of 200');
  await playground.getByRole('button', { name: 'Play' }).click();
  await expect(label).not.toContainText('Step 0 of 200'); // it is moving
});

test('a good CSV file is drawn, and bad files give a clear message', async ({ page }) => {
  const playground = await openPlayground(page);
  await playground.getByLabel('Data', { exact: true }).selectOption('csv');
  const fileInput = playground.locator('input[type="file"]');

  const rows = Array.from({ length: 10 }, (_, i) => `${i + 1},${3 * (i + 1) + (i % 2)}`);
  await fileInput.setInputFiles(csv('good.csv', ['size,price', ...rows].join('\n')));
  await expect(playground.locator('.plot-point')).toHaveCount(10);
  await expect(playground.getByLabel('Scale the inputs')).toBeChecked();
  await expect(playground.locator('.plot-axis-label').first()).toHaveText('size');

  await fileInput.setInputFiles(csv('empty.csv', ''));
  await expect(playground.locator('.csv-error')).toHaveText('This file is empty.');
  await expect(playground.locator('.plot-point')).toHaveCount(30); // back to the built-in data

  await fileInput.setInputFiles(csv('words.csv', 'city,country\nPune,India\nParis,France'));
  await expect(playground.locator('.csv-error')).toHaveText(
    'This file has no columns with numbers. The graph needs numbers to draw.',
  );
});

test('a column name that looks like page markup is shown as plain text', async ({ page }) => {
  const playground = await openPlayground(page);
  await playground.getByLabel('Data', { exact: true }).selectOption('csv');
  await playground
    .locator('input[type="file"]')
    .setInputFiles(csv('markup.csv', '<img src=x onerror="window.hacked=1">,y\n1,2\n2,4\n3,7'));

  await expect(playground.locator('.plot-point')).toHaveCount(3);
  expect(await page.evaluate(() => (window as unknown as { hacked?: number }).hacked)).toBeUndefined();
  await expect(playground.locator('img[src="x"]')).toHaveCount(0);
});

test('the dark theme is remembered after a reload', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'light' });
  await page.goto(TOPIC);
  await page.locator('#theme-toggle').click();
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark');

  await page.reload();
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark');
  await expect(page.locator('#theme-toggle')).toHaveText('Light theme');
});

test('theme and classroom switches still work when browser storage is blocked (Review Focus 4)', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (error) => errors.push(error.message));
  await page.addInitScript(() => {
    Object.defineProperty(window, 'localStorage', {
      get() {
        throw new Error('storage is blocked');
      },
    });
  });
  await page.emulateMedia({ colorScheme: 'light' });
  await page.goto(TOPIC);

  await page.locator('#theme-toggle').click();
  await page.locator('#classroom-toggle').click();

  await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark');
  await expect(page.locator('html')).toHaveAttribute('data-classroom', 'on');
  expect(errors).toEqual([]);
});

test('a device without 3D graphics shows the still picture instead (Review Focus 5)', async ({ page }) => {
  await page.addInitScript(() => {
    const original = HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.getContext = function (this: HTMLCanvasElement, kind: string, ...rest: unknown[]) {
      if (kind.startsWith('webgl')) return null;
      return (original as (...args: unknown[]) => unknown).call(this, kind, ...rest);
    } as typeof original;
  });
  const playground = await openPlayground(page);
  await playground.locator('.surface3d').scrollIntoViewIfNeeded();

  const still = playground.locator('.surface3d-still');
  await expect(still.locator('img')).toBeVisible();
  await expect(still).toContainText('This device cannot show the 3D graph that you can turn.');
  expect(await still.locator('img').evaluate((img: HTMLImageElement) => img.naturalWidth)).toBeGreaterThan(0); // the picture file exists
});

test('on a phone the page does not scroll sideways, and 3D waits for a tap', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  const playground = await openPlayground(page);

  const sideways = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
  expect(sideways).toBeLessThanOrEqual(0);

  await playground.locator('.surface3d').scrollIntoViewIfNeeded();
  await playground.getByRole('button', { name: 'Load 3D graph' }).click();
  await expect(playground.locator('.surface3d-plot canvas').first()).toBeVisible({ timeout: 20_000 });
});

test('on a 1024 x 768 projector in classroom mode every control stays inside the playground', async ({ page }) => {
  await page.setViewportSize({ width: 1024, height: 768 });
  const playground = await openPlayground(page);
  await page.locator('#classroom-toggle').click();
  await expect(page.locator('html')).toHaveAttribute('data-classroom', 'on');

  const sideways = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
  expect(sideways).toBeLessThanOrEqual(0);

  const frame = await box(playground);
  const controls = playground.locator('button:visible, select:visible, input:visible');
  for (const control of await controls.all()) {
    const b = await box(control);
    expect(b.x, await control.evaluate((el) => el.outerHTML.slice(0, 80))).toBeGreaterThanOrEqual(frame.x);
    expect(b.x + b.width).toBeLessThanOrEqual(frame.x + frame.width + 1);
  }
});

test('the quiz says why an answer is wrong', async ({ page }) => {
  await page.goto(TOPIC);
  const first = page.locator('.quiz > li').first();
  await first.scrollIntoViewIfNeeded();
  await page.waitForSelector('astro-island[component-url*="Quiz"]:not([ssr])');

  await first.getByRole('button', { name: 'Every student scores 8.' }).click();

  await expect(first.locator('.quiz-why')).toContainText('Not quite.');
  await expect(first.locator('.quiz-why')).toContainText('The slope tells how much the prediction changes');
});

test('a glossary word shows its meaning when focused', async ({ page }) => {
  await page.goto(TOPIC);
  const term = page.locator('.term', { hasText: 'feature' }).first();
  await term.focus();
  await expect(term.locator('.term-tip')).toBeVisible();
  await expect(term.locator('.term-tip')).toContainText('One piece of information we give the model as input.');
});

// ---- Added after the Milestone 1 review ----

test('a learning rate just past the safe limit shows the warning too', async ({ page }) => {
  const playground = await openPlayground(page);
  await playground.locator('#lr-slider-input').fill('0.089');
  await expect(playground.locator('.playground-message')).toHaveText(BLOW_UP);
});

test.describe('before the page scripts have run', () => {
  test.use({ javaScriptEnabled: false, viewport: { width: 390, height: 844 } });

  test('on a phone the graph does not push the page sideways', async ({ page }) => {
    await page.goto(TOPIC);
    const sideways = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
    expect(sideways).toBeLessThanOrEqual(0);

    const box = await page.locator('.plot2d-box').boundingBox();
    const svg = await page.locator('.plot2d-box svg').boundingBox();
    expect(svg!.width).toBeLessThanOrEqual(box!.width + 1);
    expect(svg!.height).toBeLessThanOrEqual(box!.height + 1);
  });
});
