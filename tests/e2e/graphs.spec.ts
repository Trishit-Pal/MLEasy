import { expect, test, type Locator, type Page } from '@playwright/test';
import { openPlayground } from './helpers';

// Behaviour shared by every 2D graph (Plot2D) and every 3D graph (Surface3D), checked on lessons where it is easy to see.
const LINEAR = '/topics/regression/linear-regression/';
const GRADIENT = '/topics/optimization/gradient-descent/';
const KEY_STEP = 0.01; // an arrow key moves a point by 1% of the axis range
const LOAD_3D = { timeout: 20_000 };

async function box(locator: Locator) {
  const result = await locator.boundingBox();
  if (!result) throw new Error('element is not visible');
  return result;
}

/** The middle of a point's mark, in page pixels. */
async function centreOf(point: Locator) {
  const b = await box(point.locator('.plot-mark'));
  return { x: b.x + b.width / 2, y: b.y + b.height / 2 };
}

const pageScrollY = (page: Page) => page.evaluate(() => window.scrollY);

/** Sends raw touches, so the browser makes the pointer events (and the pointercancel) itself. Needs `hasTouch`. */
async function fingers(page: Page) {
  const cdp = await page.context().newCDPSession(page);
  return (type: 'touchStart' | 'touchMove' | 'touchEnd' | 'touchCancel', at?: { x: number; y: number }) =>
    cdp.send('Input.dispatchTouchEvent', { type, touchPoints: at ? [at] : [] });
}

/** Focuses the control just before the graph, then presses Tab, as a keyboard user does. */
async function tabToGraph(page: Page, playground: Locator) {
  await playground.getByLabel('Data', { exact: true }).focus();
  await page.keyboard.press('Tab');
}

test.describe('2D graphs', () => {
  test('a point reached with Tab moves by 1% of the axis range per arrow key, and Ctrl+arrow leaves it alone', async ({ page }) => {
    const playground = await openPlayground(page, LINEAR);
    const point = playground.locator('.plot-point[data-index="0"]');
    const readout = playground.locator('.playback-label');
    const line = playground.locator('.plot2d-box .plot-line--model');
    const lineEnds = () => line.evaluate((el) => ['x1', 'y1', 'x2', 'y2'].map((name) => el.getAttribute(name)).join(' '));
    const frame = await box(playground.locator('.plot-frame'));
    const stepX = frame.width * KEY_STEP;
    const stepY = frame.height * KEY_STEP;

    await tabToGraph(page, playground);
    await expect(point).toBeFocused();
    const start = await centreOf(point);
    const startReadout = await readout.textContent();
    const startLine = await lineEnds();

    await page.keyboard.press('ArrowRight');
    await expect.poll(async () => (await centreOf(point)).x - start.x).toBeCloseTo(stepX, 0);
    expect((await centreOf(point)).y).toBeCloseTo(start.y, 0);
    await expect(readout).not.toHaveText(startReadout!); // the line was trained again on the moved point
    expect(await lineEnds()).not.toBe(startLine);

    await page.keyboard.press('Control+ArrowRight'); // a browser shortcut, not a move
    await page.keyboard.press('ArrowUp'); // handled after Ctrl+ArrowRight, so once it shows, the Ctrl press is done
    await expect.poll(async () => start.y - (await centreOf(point)).y).toBeCloseTo(stepY, 0);
    expect((await centreOf(point)).x - start.x).toBeCloseTo(stepX, 0); // Ctrl+ArrowRight did not move it

    await page.keyboard.press('ArrowLeft');
    await page.keyboard.press('ArrowDown');
    await expect.poll(async () => (await centreOf(point)).x).toBeCloseTo(start.x, 0);
    await expect.poll(async () => (await centreOf(point)).y).toBeCloseTo(start.y, 0);
    await expect(point).toBeFocused();
  });

  test('N and P pick the next and the previous point, wrap around at the ends, and the focus follows', async ({ page }) => {
    const playground = await openPlayground(page, LINEAR);
    const points = playground.locator('.plot-point');
    await expect(points).toHaveCount(30);
    const point = (index: number) => playground.locator(`.plot-point[data-index="${index}"]`);

    await tabToGraph(page, playground);
    await expect(point(0)).toBeFocused();

    await page.keyboard.press('n');
    await expect(point(1)).toBeFocused();
    await page.keyboard.press('p');
    await expect(point(0)).toBeFocused();
    await page.keyboard.press('p'); // before the first point comes the last one
    await expect(point(29)).toBeFocused();
    await expect(point(29)).toHaveAttribute('tabindex', '0'); // Tab comes back to the picked point
    await expect(point(0)).toHaveAttribute('tabindex', '-1');
    await page.keyboard.press('n'); // after the last point comes the first one
    await expect(point(0)).toBeFocused();
  });

  test.describe('with a finger', () => {
    test.use({ hasTouch: true });

    test('a tap on empty graph space adds a point', async ({ page }) => {
      const playground = await openPlayground(page, LINEAR);
      await expect(playground.locator('.plot-point')).toHaveCount(30);
      const frame = await box(playground.locator('.plot-frame'));

      await page.touchscreen.tap(frame.x + 30, frame.y + 30); // top-left corner of the graph, away from the dots

      await expect(playground.locator('.plot-point')).toHaveCount(31);
      await expect(playground.locator('.plot-point--added')).toHaveCount(1);
    });

    test('a tap on a point selects it and adds no point', async ({ page }) => {
      const playground = await openPlayground(page, LINEAR);
      await expect(playground.locator('.plot-point')).toHaveCount(30);
      const point = playground.locator('.plot-point[data-index="5"]');
      await expect(point).toHaveAttribute('tabindex', '-1'); // point 0 is selected at the start
      const start = await centreOf(point);

      await page.touchscreen.tap(start.x, start.y); // touch start and end, no move

      await expect(point).toHaveAttribute('tabindex', '0'); // Tab now comes back to this point
      await expect(playground.locator('.plot-point[data-index="0"]')).toHaveAttribute('tabindex', '-1');
      await expect(playground.locator('.plot-point')).toHaveCount(30);
      const end = await centreOf(point);
      expect(end.x).toBeCloseTo(start.x, 0);
      expect(end.y).toBeCloseTo(start.y, 0);
    });

    test('a finger dragged from a point moves the point', async ({ page }) => {
      const playground = await openPlayground(page, LINEAR);
      const touch = await fingers(page);
      const point = playground.locator('.plot-point[data-index="0"]');
      const start = await centreOf(point);
      const target = { x: start.x + 120, y: start.y - 60 };
      const scrolledBefore = await pageScrollY(page);

      await touch('touchStart', start);
      for (let i = 1; i <= 5; i++) await touch('touchMove', { x: start.x + (120 * i) / 5, y: start.y - (60 * i) / 5 });
      await touch('touchEnd');

      await expect.poll(async () => (await centreOf(point)).x).toBeCloseTo(target.x, 0);
      expect((await centreOf(point)).y).toBeCloseTo(target.y, 0);
      await expect(playground.locator('.plot-point')).toHaveCount(30); // a drag adds nothing
      expect(await pageScrollY(page)).toBe(scrolledBefore); // the finger moved the point, not the page
    });

    test('a finger swiped up from empty graph space scrolls the page and adds no point', async ({ page }) => {
      const playground = await openPlayground(page, LINEAR);
      const touch = await fingers(page);
      await expect(playground.locator('.plot-point')).toHaveCount(30);
      const frame = await box(playground.locator('.plot-frame'));
      const from = { x: frame.x + 30, y: frame.y + 30 }; // top-left corner of the graph, away from the dots
      const scrolledBefore = await pageScrollY(page);

      await touch('touchStart', from);
      for (let i = 1; i <= 8; i++) await touch('touchMove', { x: from.x, y: from.y - 15 * i });
      await touch('touchEnd');

      await expect.poll(() => pageScrollY(page)).toBeGreaterThan(scrolledBefore);
      await expect(playground.locator('.plot-point')).toHaveCount(30);
    });

    test('a cancelled drag ends cleanly: the point stays where it was put, and a click adds a point as usual', async ({ page }) => {
      const playground = await openPlayground(page, LINEAR);
      const touch = await fingers(page);
      const point = playground.locator('.plot-point[data-index="0"]');
      const frame = await box(playground.locator('.plot-frame'));
      const start = await centreOf(point);
      const putAt = { x: start.x + 20, y: start.y };

      await touch('touchStart', start);
      await touch('touchMove', putAt);
      await expect.poll(async () => (await centreOf(point)).x).toBeCloseTo(putAt.x, 0);
      await touch('touchCancel'); // the browser fires pointercancel, as when it takes the touch for itself

      // A pointer moving over the graph after the cancel must not carry the point along.
      await page.mouse.move(frame.x + frame.width * 0.7, frame.y + frame.height * 0.7, { steps: 5 });
      await page.mouse.click(frame.x + 30, frame.y + 30); // empty space: adds a point
      await expect(playground.locator('.plot-point')).toHaveCount(31);

      const end = await centreOf(point); // the moves above were handled before the click
      expect(end.x).toBeCloseTo(putAt.x, 0);
      expect(end.y).toBeCloseTo(putAt.y, 0);
    });
  });

  test.describe('with a finger on a phone', () => {
    test.use({ viewport: { width: 390, height: 844 }, hasTouch: true });

    test('a finger dragged from a point moves the point, adds none and does not scroll the page', async ({ page }) => {
      const playground = await openPlayground(page, LINEAR);
      await expect(playground.locator('.plot-point')).toHaveCount(30);
      const touch = await fingers(page);
      const point = playground.locator('.plot-point[data-index="0"]');
      const frame = await box(playground.locator('.plot-frame'));
      const start = await centreOf(point);
      const move = { x: frame.width / 4, y: -frame.height / 8 }; // fits inside the narrow graph
      const target = { x: start.x + move.x, y: start.y + move.y };
      expect(target.x).toBeLessThan(frame.x + frame.width);
      expect(target.y).toBeGreaterThan(frame.y);
      const scrolledBefore = await pageScrollY(page);

      await touch('touchStart', start);
      for (let i = 1; i <= 5; i++) await touch('touchMove', { x: start.x + (move.x * i) / 5, y: start.y + (move.y * i) / 5 });
      await touch('touchEnd');

      await expect.poll(async () => (await centreOf(point)).x).toBeCloseTo(target.x, 0);
      expect((await centreOf(point)).y).toBeCloseTo(target.y, 0);
      await expect(playground.locator('.plot-point')).toHaveCount(30);
      expect(await pageScrollY(page)).toBe(scrolledBefore);
    });

    test('a finger swiped up from empty graph space scrolls the page and adds no point', async ({ page }) => {
      const playground = await openPlayground(page, LINEAR);
      await expect(playground.locator('.plot-point')).toHaveCount(30);
      const touch = await fingers(page);
      const frame = await box(playground.locator('.plot-frame'));
      const from = { x: frame.x + 30, y: frame.y + 30 }; // top-left corner of the graph, away from the dots
      const scrolledBefore = await pageScrollY(page);

      await touch('touchStart', from);
      for (let i = 1; i <= 8; i++) await touch('touchMove', { x: from.x, y: from.y - 15 * i });
      await touch('touchEnd');

      await expect.poll(() => pageScrollY(page)).toBeGreaterThan(scrolledBefore);
      await expect(playground.locator('.plot-point')).toHaveCount(30);
    });
  });
});

test.describe('3D graphs', () => {
  type PlotlyElement = HTMLElement & {
    _fullLayout?: { font: { color: string }; scene: { camera: { eye: unknown }; xaxis: { color: string } } };
    data?: { z: number[][] }[];
  };

  /** Opens the lesson with the 3D graph near the screen and waits until it is drawn. */
  async function open3D(page: Page, url: string): Promise<Locator> {
    await openPlayground(page, url);
    const graph = page.locator('.surface3d');
    await graph.evaluate((el) => el.scrollIntoView({ block: 'center', behavior: 'instant' }));
    await expect(graph.locator('canvas')).toHaveCount(1, LOAD_3D);
    return graph;
  }

  async function scrollToTop(page: Page) {
    await page.evaluate(() => window.scrollTo({ top: 0, behavior: 'instant' }));
  }

  async function scrollBack(graph: Locator) {
    await graph.evaluate((el) => el.scrollIntoView({ block: 'center', behavior: 'instant' }));
  }

  const eyeOf = (graph: Locator) =>
    graph.locator('.surface3d-plot').evaluate((el: PlotlyElement) => JSON.stringify(el._fullLayout?.scene.camera.eye ?? null));

  const pageHeight = (page: Page) => page.evaluate(() => document.documentElement.scrollHeight);

  test('a 3D graph scrolled far away is freed and keeps its box, and is drawn again when it comes back', async ({ page }) => {
    const graph = await open3D(page, LINEAR);
    const height = await pageHeight(page);
    const boxHeight = (await box(graph)).height;

    await scrollToTop(page);
    await expect(graph.locator('canvas')).toHaveCount(0); // the WebGL canvas is gone
    await expect(graph.locator('.surface3d-plot')).toBeEmpty();
    await expect(graph.locator('.surface3d-wait')).toHaveCount(1); // the reserved box waits for the graph
    expect(await pageHeight(page)).toBe(height);
    expect((await graph.boundingBox())!.height).toBe(boxHeight);

    await scrollBack(graph);
    await expect(graph.locator('canvas')).toHaveCount(1, LOAD_3D);
    await expect(graph.locator('.surface3d-wait')).toHaveCount(0);
    expect(await pageHeight(page)).toBe(height);
    expect((await box(graph)).height).toBe(boxHeight);
  });

  test('a 3D graph remembers how it was turned after it was freed and drawn again, every time', async ({ page }) => {
    const graph = await open3D(page, LINEAR);

    /** Drags across the middle of the graph to turn it, and returns the new camera once it has changed. */
    async function turn(dx: number, dy: number) {
      const before = await eyeOf(graph);
      const area = await box(graph.locator('.surface3d-plot'));
      await page.mouse.move(area.x + area.width / 2, area.y + area.height / 2);
      await page.mouse.down();
      await page.mouse.move(area.x + area.width / 2 + dx, area.y + area.height / 2 + dy, { steps: 10 });
      await page.mouse.up();
      await expect.poll(() => eyeOf(graph)).not.toBe(before);
      return eyeOf(graph);
    }

    async function freeAndDrawAgain() {
      await scrollToTop(page);
      await expect(graph.locator('canvas')).toHaveCount(0);
      await scrollBack(graph);
      await expect(graph.locator('canvas')).toHaveCount(1, LOAD_3D);
    }

    const turned = await turn(150, 40);
    await freeAndDrawAgain();
    await expect.poll(() => eyeOf(graph)).toBe(turned);

    // a second turn is remembered too, so the graph drawn again still listens for turns
    const turnedAgain = await turn(-150, -40);
    await freeAndDrawAgain();
    await expect.poll(() => eyeOf(graph)).toBe(turnedAgain);
  });

  test('switching the theme redraws a loaded 3D graph in the colours of the new theme, with no error', async ({ page }) => {
    const errors: string[] = [];
    page.on('console', (message) => message.type() === 'error' && errors.push(message.text()));
    page.on('pageerror', (error) => errors.push(error.message));
    await page.emulateMedia({ colorScheme: 'light' });
    const graph = await open3D(page, LINEAR);
    const plot = graph.locator('.surface3d-plot');
    const colours = () =>
      plot.evaluate((el: PlotlyElement) => ({
        font: el._fullLayout?.font.color,
        axis: el._fullLayout?.scene.xaxis.color,
        text: getComputedStyle(document.documentElement).getPropertyValue('--text').trim(),
      }));
    const light = await colours();
    expect(light.font).toBe(light.text);

    await page.locator('#theme-toggle').click();
    await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark');

    const darkText = (await colours()).text;
    expect(darkText).not.toBe(light.text);
    await expect.poll(colours).toEqual({ font: darkText, axis: darkText, text: darkText });
    await expect(graph.locator('canvas')).toHaveCount(1);
    expect(errors).toEqual([]);
  });

  test('switching surfaces and scrolling never leaves more live WebGL canvases than 3D graphs near the screen', async ({ page }) => {
    // Count every WebGL context the page makes; a live one is on a canvas that is still in the page.
    await page.addInitScript(() => {
      const made: { canvas: HTMLCanvasElement; context: WebGLRenderingContext }[] = [];
      (window as unknown as { liveWebGL(): number }).liveWebGL = () =>
        made.filter(({ canvas, context }) => canvas.isConnected && !context.isContextLost()).length;
      const original = HTMLCanvasElement.prototype.getContext;
      HTMLCanvasElement.prototype.getContext = function (this: HTMLCanvasElement, kind: string, ...rest: unknown[]) {
        const context = (original as (...args: unknown[]) => unknown).call(this, kind, ...rest) as WebGLRenderingContext | null;
        if (context && kind.startsWith('webgl') && !made.some((m) => m.context === context)) made.push({ canvas: this, context });
        return context;
      } as typeof original;
    });
    const liveWebGL = () => page.evaluate(() => (window as unknown as { liveWebGL(): number }).liveWebGL());
    const firstHeight = (graph: Locator) =>
      graph.locator('.surface3d-plot').evaluate((el: PlotlyElement) => el.data?.[0]?.z?.[0]?.[0] ?? null);

    const graph = await open3D(page, GRADIENT);
    await expect(page.locator('.surface3d')).toHaveCount(1); // this lesson has one 3D graph
    expect(await liveWebGL()).toBe(1);

    const surface = page.locator('.playground').first().getByLabel('Surface', { exact: true });
    for (const id of ['valley', 'bumpy', 'bowl']) {
      const before = await firstHeight(graph);
      await surface.selectOption(id);
      await scrollBack(graph);
      await expect.poll(() => firstHeight(graph)).not.toBe(before); // the new surface is drawn
      expect(await liveWebGL()).toBe(1);
    }

    await scrollToTop(page);
    await expect.poll(liveWebGL).toBe(0); // no 3D graph near the screen: nothing live
    await scrollBack(graph);
    await expect(graph.locator('canvas')).toHaveCount(1, LOAD_3D);
    expect(await liveWebGL()).toBe(1);
  });
});

test.describe('playground link sharing and PNG export', () => {
  test('Copy link writes a hash snapshot that restores the active distribution and slider on a fresh page', async ({ page, context }) => {
    const playground = await openPlayground(page, '/topics/probability/discrete-distributions/');
    await playground.getByRole('button', { name: 'Poisson' }).click();
    await playground.locator('#rate-slider-input').fill('4.5');
    await playground.getByRole('button', { name: 'Copy link' }).click();

    const sharedUrl = page.url();
    expect(sharedUrl).toContain('#pg-four-ways-to-count-chance?');

    const fresh = await context.newPage();
    await fresh.goto(sharedUrl);
    const restored = fresh.locator('#pg-four-ways-to-count-chance');
    await restored.locator('xpath=ancestor::astro-island[not(@ssr)]').waitFor();
    await expect(restored.getByRole('button', { name: 'Poisson' })).toHaveAttribute('aria-pressed', 'true');
    await expect(restored.locator('#rate-slider-input')).toHaveValue('4.5');
    await expect(restored.locator('.metric-tile').first().locator('.metric-value')).toHaveText('4.5');
    await fresh.close();
  });

  test('Save PNG downloads a valid PNG image on plot playgrounds and stays hidden on pure-table playgrounds', async ({ page }) => {
    const playground = await openPlayground(page, '/topics/probability/discrete-distributions/');
    const downloadPromise = page.waitForEvent('download');
    await playground.getByRole('button', { name: 'Save PNG' }).click();
    const download = await downloadPromise;
    expect(download.suggestedFilename()).toBe('four-ways-to-count-chance.png');

    const stream = await download.createReadStream();
    const chunks: Buffer[] = [];
    for await (const chunk of stream) chunks.push(Buffer.from(chunk));
    const bytes = Buffer.concat(chunks);
    expect(bytes.length).toBeGreaterThan(2000);
    // PNG magic signature: 89 50 4E 47
    expect([...bytes.subarray(0, 4)]).toEqual([0x89, 0x50, 0x4e, 0x47]);

    const tablePlayground = await openPlayground(page, '/topics/probability/random-variables/', 1);
    await expect(tablePlayground.getByRole('button', { name: 'Save PNG' })).toHaveCount(0);
  });
});
