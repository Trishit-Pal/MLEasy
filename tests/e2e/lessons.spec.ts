import { existsSync } from 'node:fs';
import { expect, test, type Locator, type Page } from '@playwright/test';
import { SECTIONS, allTopics } from '../../src/data/sections';

// One entry per finished lesson (besides Linear regression, which has its own spec file).
const LESSONS = [
  '/topics/regression/linear-regression/',
  '/topics/optimization/gradient-descent/',
  '/topics/optimization/momentum/',
  '/topics/optimization/adagrad-rmsprop/',
  '/topics/optimization/adam/',
  '/topics/optimization/learning-rate-schedules/',
  '/topics/optimization/stochastic-gradient-descent/',
  '/topics/core/overfitting-underfitting/',
  '/topics/core/train-test-split/',
  '/topics/core/metrics/',
  '/topics/core/feature-scaling/',
  '/topics/core/hyperparameter-tuning/',
  '/topics/starter/slopes-derivatives-gradients/',
  '/topics/starter/vectors-and-matrices/',
  '/topics/starter/probability-basics/',
  '/topics/starter/numpy-basics/',
  '/topics/starter/what-is-ml/',
  '/topics/regression/polynomial-regression/',
  '/topics/regression/ridge-lasso/',
  '/topics/classification/logistic-regression/',
  '/topics/classification/softmax-regression/',
  '/topics/classification/k-nearest-neighbours/',
  '/topics/classification/naive-bayes/',
  '/topics/classification/support-vector-machines/',
  '/topics/trees/decision-tree/',
  '/topics/trees/random-forest/',
  '/topics/trees/adaboost/',
  '/topics/trees/gradient-boosting/',
  '/topics/trees/xgboost-lightgbm/',
  '/topics/unsupervised/k-means/',
  '/topics/unsupervised/hierarchical-clustering/',
  '/topics/unsupervised/dbscan/',
  '/topics/unsupervised/gaussian-mixtures/',
  '/topics/unsupervised/pca/',
  '/topics/unsupervised/anomaly-detection/',
  '/topics/unsupervised/tsne-umap/',
  '/topics/neural/perceptron/',
  '/topics/neural/multi-layer-network/',
  '/topics/neural/backpropagation/',
  '/topics/neural/training-tricks/',
  '/topics/wrap-up/which-algorithm-when/',
  '/topics/wrap-up/full-project/',
];

/** Opens a lesson and waits until its first playground is live, with the 2D graph in the middle of the screen. */
async function openPlayground(page: Page, url: string): Promise<Locator> {
  await page.goto(url);
  const playground = page.locator('.playground').first();
  await playground.scrollIntoViewIfNeeded();
  await page.waitForSelector('.playground >> xpath=ancestor::astro-island[not(@ssr)]');
  // a playground without a graph at the start (backpropagation) is left where it is
  const graph = playground.locator('.plot2d-box').first();
  if ((await graph.count()) > 0) await graph.evaluate((el) => el.scrollIntoView({ block: 'center', behavior: 'instant' }));
  return playground;
}

/**
 * Clicks inside the first graph of a playground, at a share of its width and height.
 * The page scrolls smoothly (for example after a slider below the graph was filled in), so the place of the graph
 * is measured only when it has stopped moving, right before the click.
 */
async function clickInGraph(page: Page, playground: Locator, shareX: number, shareY: number): Promise<void> {
  const frame = playground.locator('.plot-frame').first();
  await playground.locator('.plot2d-box').first().evaluate((el) => el.scrollIntoView({ block: 'center', behavior: 'instant' }));
  let box = (await frame.boundingBox())!;
  for (let tries = 0; tries < 20; tries++) {
    await page.waitForTimeout(100);
    const next = (await frame.boundingBox())!;
    const isStill = next.x === box.x && next.y === box.y;
    box = next;
    if (isStill) break;
  }
  await page.mouse.click(box.x + box.width * shareX, box.y + box.height * shareY);
}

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

    test('has five quiz questions and a summary card', async ({ page }) => {
      await page.goto(url);
      await expect(page.locator('.quiz > li')).toHaveCount(5);
      await expect(page.locator('.summary-card section')).toHaveCount(4);
    });
  });
}

test.describe('optimizer playground (Gradient descent lesson)', () => {
  const url = '/topics/optimization/gradient-descent/';

  test('steps that are too big give the warning and the table says "blew up"', async ({ page }) => {
    const playground = await openPlayground(page, url);
    await playground.getByLabel('Surface', { exact: true }).selectOption('valley');
    await playground.locator('#lr-slider-input').fill('0.3');

    await expect(playground.locator('.playground-message')).toHaveText(
      'The steps got too big and Gradient descent blew up. Try a smaller learning rate.',
    );
    await expect(playground.locator('.optimizer-table tbody tr').first()).toContainText('blew up');
    await expect(playground).not.toContainText('NaN');
  });

  test('clicking the map moves the start of the walk there', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const start = playground.locator('.plot-point').first();
    const before = await start.boundingBox();
    const frame = (await playground.locator('.plot-frame').first().boundingBox())!;

    await page.mouse.click(frame.x + frame.width * 0.8, frame.y + frame.height * 0.8);

    const after = await start.boundingBox();
    expect(Math.abs(after!.x - before!.x)).toBeGreaterThan(50);
    expect(Math.abs(after!.x + after!.width / 2 - (frame.x + frame.width * 0.8))).toBeLessThan(6);
  });

  test('playback shortens the path when stepping back to the first step', async ({ page }) => {
    const playground = await openPlayground(page, url);
    await expect(playground.locator('.playback-label').first()).toHaveText('Step 50 of 50');
    await playground.getByRole('button', { name: 'First', exact: true }).click();
    await expect(playground.locator('.playback-label').first()).toHaveText('Step 0 of 50');
    await expect(playground.locator('.optimizer-table tbody td').first()).toHaveText('25'); // the height at the start of the bowl
  });
});

test.describe('learning rate schedules lesson', () => {
  const url = '/topics/optimization/learning-rate-schedules/';

  test('picking a schedule changes the result and draws the learning rate graph', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const result = playground.locator('.optimizer-table tbody td').nth(1);
    await expect(result).toHaveText('not reached'); // constant 0.1 jumps across the valley for ever

    await playground.getByLabel('Schedule', { exact: true }).selectOption('step');
    await expect(result).toHaveText('26 steps');

    await playground.getByLabel('Schedule', { exact: true }).selectOption('cosine');
    await expect(result).toHaveText('24 steps');
    await expect(playground.locator('.plot-small .plot-path-line')).toHaveCount(1);
  });
});

test.describe('stochastic gradient descent lesson', () => {
  const url = '/topics/optimization/stochastic-gradient-descent/';

  test('the table counts the points each walker has looked at', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const seen = playground.locator('.optimizer-table tbody tr td:last-child');
    await expect(seen).toHaveText(['3,000', '500', '100']);

    await playground.locator('#batch-slider-input').fill('20');
    await expect(seen).toHaveText(['3,000', '2,000', '100']);
    await expect(playground.locator('.optimizer-table tbody tr').nth(1)).toContainText('Mini-batch of 20 points');
  });

  test('"shuffle again" changes the shaky paths', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const onePointPath = playground.locator('.plot2d-box').first().locator('.plot-path.series-2 .plot-path-line');
    const before = await onePointPath.getAttribute('points');
    await playground.getByRole('button', { name: 'Shuffle again' }).click();
    expect(await onePointPath.getAttribute('points')).not.toBe(before);
  });

  test('a learning rate that is too big gives the warning', async ({ page }) => {
    const playground = await openPlayground(page, url);
    await playground.locator('#lr-slider-input').fill('1.1');
    await expect(playground.locator('.playground-message')).toContainText('blew up. Try a smaller learning rate.');
    await expect(playground).not.toContainText('NaN');
  });
});

test.describe('overfitting and underfitting lesson', () => {
  const url = '/topics/core/overfitting-underfitting/';

  test('the degree slider moves from "too simple" to "about right" to "too flexible"', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const readout = playground.locator('.playground-readout');
    await expect(readout).toContainText('Degree 1 · training loss = 37.4 · test loss = 58.6');
    await expect(readout).toContainText('Too simple (underfitting)');

    await playground.locator('#degree-slider-input').fill('5');
    await expect(readout).toContainText('test loss = 9.74');
    await expect(readout).toContainText('About right');

    await playground.locator('#degree-slider-input').fill('9');
    await expect(readout).toContainText('training loss = 1.95 · test loss = 1120');
    await expect(readout).toContainText('Too flexible (overfitting)');
  });

  test('a degree too high for the number of points is cut down and the page says so (Review Focus 3)', async ({ page }) => {
    const playground = await openPlayground(page, url);
    await playground.locator('#train-slider-input').fill('5');
    await playground.locator('#degree-slider-input').fill('12');
    await expect(playground.locator('.playground-message')).toHaveText(
      'With 5 training points the degree cannot be higher than 4, so degree 4 is used.',
    );
    await expect(playground.locator('.playground-readout')).toContainText('Degree 4 · training loss = 0.000');
    await expect(playground).not.toContainText('NaN');
  });
});

test.describe('train/test split lesson', () => {
  const url = '/topics/core/train-test-split/';

  test('one split shows the two losses, and shuffling changes the test loss', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const readout = playground.locator('.playground-readout');
    await expect(readout).toContainText('21 points for training, 9 for testing · training loss = 12.6 · test loss = 18.7');
    await playground.getByRole('button', { name: 'Shuffle again' }).click();
    await expect(readout).toContainText('test loss = 19.6');
  });

  test('the smallest share still leaves test points and a fitted line (Review Focus 4)', async ({ page }) => {
    const playground = await openPlayground(page, url);
    await playground.locator('#share-slider-input').fill('0.1');
    await expect(playground.locator('.playground-readout')).toContainText('27 points for training, 3 for testing');
    await expect(playground.locator('.plot-line--model').first()).toBeVisible();
    await expect(playground).not.toContainText('NaN');
  });

  test('k folds shows every fold and their average, and a fold can be picked', async ({ page }) => {
    const playground = await openPlayground(page, url);
    await playground.getByLabel('Method', { exact: true }).selectOption('kfold');
    const readout = playground.locator('.playground-readout');
    await expect(playground.locator('.fold-strip button')).toHaveCount(5);
    await expect(readout).toContainText('Average test loss of all 5 folds = 14.9');
    await expect(readout).toContainText('Fold 1 of 5 is the test fold');

    await playground.locator('.fold-strip button').nth(2).click();
    await expect(readout).toContainText('Fold 3 of 5 is the test fold');
    await expect(readout).toContainText('test loss = 20.7');
    await expect(readout).toContainText('Average test loss of all 5 folds = 14.9');
  });
});

test.describe('metrics lesson', () => {
  const url = '/topics/core/metrics/';

  test('the regression part shows the four metrics and "use the best line" improves them', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const values = playground.locator('.metric-value');
    await expect(values).toHaveText(['4.9', '32.1', '5.67', '0.776']);
    await playground.getByRole('button', { name: 'Use the best line' }).click();
    await expect(values).toHaveText(['3.06', '14', '3.75', '0.902']);
  });

  test('the threshold changes the confusion matrix and the metrics', async ({ page }) => {
    await page.goto(url);
    const playground = page.locator('.playground').nth(1);
    await playground.scrollIntoViewIfNeeded();
    await page.waitForSelector('astro-island[component-export="ClassificationMetricsPlayground"]:not([ssr])');
    const counts = playground.locator('.confusion-table strong');
    const values = playground.locator('.metric-value');
    await expect(counts).toHaveText(['15', '5', '2', '18']);
    await expect(values).toHaveText(['0.825', '0.882', '0.75', '0.811']);

    await playground.locator('#threshold-slider-input').fill('0.3');
    await expect(counts).toHaveText(['20', '0', '13', '7']);
    await expect(values.nth(2)).toHaveText('1');
  });

  test('a threshold that calls nothing "yes" shows a dash and says why, never NaN (Review Focus 5)', async ({ page }) => {
    await page.goto(url);
    const playground = page.locator('.playground').nth(1);
    await playground.scrollIntoViewIfNeeded();
    await page.waitForSelector('astro-island[component-export="ClassificationMetricsPlayground"]:not([ssr])');
    await playground.locator('#threshold-slider-input').fill('1');
    const values = playground.locator('.metric-value');
    await expect(values).toHaveText(['0.5', '—', '0', '—']);
    await expect(playground).toContainText('Nothing is called "yes" at this threshold, so precision cannot be worked out.');
    await expect(playground).not.toContainText('NaN');
  });
});

test.describe('feature scaling lesson', () => {
  const url = '/topics/core/feature-scaling/';

  test('without scaling gradient descent is stuck; with standard scaling it arrives', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const tiles = playground.locator('.metric-value');
    await expect(tiles.nth(1)).toHaveText('0.0000000012');
    await expect(tiles.nth(2)).toHaveText('202,223');
    await expect(playground.locator('.metric-tile').nth(2)).toContainText('best possible: 97,072. Not arrived.');

    await playground.getByLabel('Scaling', { exact: true }).selectOption('standard');
    await expect(tiles.nth(1)).toHaveText('0.28');
    await expect(tiles.nth(2)).toHaveText('97,072');
    await expect(playground.locator('.metric-tile').nth(2)).toContainText('Arrived.');
    await expect(playground).not.toContainText('NaN');
    await expect(playground).not.toContainText(/d[eE][-+]d/); // no number in "e" notation
  });
});

test.describe('hyperparameter tuning lesson', () => {
  const url = '/topics/core/hyperparameter-tuning/';

  test('grid and random search use the same number of tries, and the budget slider changes it', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const tiles = playground.locator('.metric-tile');
    await expect(tiles.nth(0)).toContainText('Grid search: best of 9 tries');
    await expect(tiles.nth(0)).toContainText('validation loss 10.8');
    await expect(tiles.nth(1)).toContainText('Random search: best of 9 tries');
    await expect(tiles.nth(1)).toContainText('validation loss 9.29');
    await expect(playground.locator('.plot2d-box .plot-point')).toHaveCount(18);

    await playground.locator('#budget-slider-input').fill('2');
    await expect(tiles.nth(0)).toContainText('best of 4 tries');
    await expect(tiles.nth(0)).toContainText('validation loss 56.1');
    await expect(playground.locator('.plot2d-box .plot-point')).toHaveCount(8);
  });

  test('"new random tries" changes the random result only', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const tiles = playground.locator('.metric-tile');
    const gridBefore = await tiles.nth(0).innerText();
    const randomBefore = await tiles.nth(1).innerText();
    await playground.getByRole('button', { name: 'New random tries' }).click();
    await expect(tiles.nth(1)).not.toHaveText(randomBefore);
    expect(await tiles.nth(0).innerText()).toBe(gridBefore);
  });
});

test.describe('slopes, derivatives and gradients lesson', () => {
  const url = '/topics/starter/slopes-derivatives-gradients/';

  test('moving the second point closer brings the slope to the true slope', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const readout = playground.locator('.playground-readout');
    await expect(readout).toContainText('rise ÷ run = 3 ÷ 1 = 3');
    await expect(readout).toContainText('Slope of the curve at the point (the derivative) = 2');

    await playground.locator('#gap-slider-input').fill('0.1');
    await expect(readout).toContainText('= 2.1');
    await playground.locator('#x-slider-input').fill('0');
    await expect(readout).toContainText('The slope is zero: the curve is flat here.');
  });

  test('stepping downhill on the gradient map lowers the height until the ground is flat', async ({ page }) => {
    await page.goto(url);
    const playground = page.locator('.playground').nth(1);
    await playground.scrollIntoViewIfNeeded();
    await page.waitForSelector('astro-island[component-export="GradientPlayground"]:not([ssr])');
    const readout = playground.locator('.playground-readout');
    await expect(readout).toContainText('height = 25');
    await expect(readout).toContainText('Gradient = (-8, 6)');
    await expect(playground.locator('.plot-arrow')).toHaveCount(2);

    const step = playground.getByRole('button', { name: 'Take one step downhill' });
    await step.click();
    await expect(readout).toContainText('height = 16');
    for (let i = 0; i < 60; i++) await step.click();
    await expect(readout).toContainText('The ground is flat here');
    await expect(playground.locator('.plot-arrow')).toHaveCount(0);
    await expect(playground).not.toContainText('NaN');
  });
});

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

test.describe('vectors and matrices lesson', () => {
  const url = '/topics/starter/vectors-and-matrices/';

  test('shows the sum, the dot product and the angle of the two vectors', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const readout = playground.locator('.playground-readout');
    await expect(readout).toContainText('a = (3, 1), length 3.16');
    await expect(readout).toContainText('a + b = (4, 3.5)');
    await expect(readout).toContainText('a · b = 3 × 1 + 1 × 2.5 = 5.5');
    await expect(readout).toContainText('point roughly the same way');
    await expect(playground.locator('.plot-arrow')).toHaveCount(3);
  });

  test('a matrix moves the shape, and a flat matrix is explained', async ({ page }) => {
    const playground = await openPlayground(page, url);
    await playground.getByLabel('Show', { exact: true }).selectOption('matrix');
    const readout = playground.locator('.playground-readout');
    await playground.getByLabel('Matrix', { exact: true }).selectOption('scale');
    await expect(readout).toContainText('(1, 0) goes to (2, 0)');
    await expect(readout).toContainText('Areas become 4 times as big.');

    await playground.getByLabel('Matrix', { exact: true }).selectOption('squash');
    await expect(readout).toContainText('squashes the whole shape onto one line');

    await playground.locator('#cell-01-slider-input').fill('0.3');
    await expect(playground.getByLabel('Matrix', { exact: true })).toHaveValue('custom');
    await expect(playground).not.toContainText('NaN');
  });
});

test.describe('probability basics lesson', () => {
  const url = '/topics/starter/probability-basics/';

  test('more throws bring the share close to the true chance', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const readout = playground.locator('.playground-readout');
    await expect(readout).toHaveText('53 of 100 throws gave heads. Share = 0.53. True chance = 0.5.');
    await playground.locator('#throws-slider-input').fill('2000');
    await expect(readout).toContainText('1011 of 2000 throws gave heads. Share = 0.505.');
    await playground.getByLabel('Throw', { exact: true }).selectOption('die');
    await expect(readout).toContainText('gave a six');
    await expect(playground.locator('.optimizer-table thead th')).toHaveCount(7);
  });

  test('the bell curve gives 68.3%, 95.4% and 99.7% for one, two and three spreads', async ({ page }) => {
    await page.goto(url);
    const playground = page.locator('.playground').nth(1);
    await playground.scrollIntoViewIfNeeded();
    await page.waitForSelector('astro-island[component-export="BellPlayground"]:not([ssr])');
    const readout = playground.locator('.playground-readout');
    await expect(readout).toContainText('between -1 and 1 = 68.3%');
    await playground.getByRole('button', { name: '2 spreads' }).click();
    await expect(readout).toContainText('95.4%');
    await playground.getByRole('button', { name: '3 spreads' }).click();
    await expect(readout).toContainText('99.7%');

    await playground.locator('#spread-slider-input').fill('0.3');
    await playground.locator('#samples-slider-input').fill('1000');
    await expect(readout).toContainText('of the 1000 random values');
    await expect(playground.locator('.plot-bar').first()).toBeVisible();
    await expect(playground).not.toContainText('NaN');
  });
});

test.describe('NumPy basics lesson', () => {
  const url = '/topics/starter/numpy-basics/';

  /** The array calculator has no 2D graph at its top, so it is opened without the usual scroll-to-graph. */
  async function openCalculator(page: Page): Promise<Locator> {
    await page.goto(url);
    const playground = page.locator('.playground').first();
    await playground.scrollIntoViewIfNeeded();
    await page.waitForSelector('.playground >> xpath=ancestor::astro-island[not(@ssr)]');
    return playground;
  }

  test('shows the NumPy code and the result of the chosen operation', async ({ page }) => {
    const playground = await openCalculator(page);
    const readout = playground.locator('.playground-readout');
    await expect(readout).toContainText('NumPy code: a + b');
    await expect(readout).toContainText('Result: [3 5 7 8 7]');

    await playground.getByLabel('Operation', { exact: true }).selectOption('dot');
    await expect(readout).toContainText('NumPy code: a @ b');
    await expect(readout).toContainText('Result: 40');

    await playground.getByLabel('Operation', { exact: true }).selectOption('filter');
    await expect(readout).toContainText('Result: [4 6]');
  });

  test('typing a number changes the result; an emptied box counts as 0 and never shows NaN', async ({ page }) => {
    const playground = await openCalculator(page);
    const first = playground.getByLabel('a, position 0');
    await first.fill('9');
    await expect(playground.locator('.playground-readout')).toContainText('[11  5  7  8  7]');
    await first.fill('');
    await expect(playground.locator('.playground-readout')).toContainText('[2 5 7 8 7]');
    await expect(playground).not.toContainText('NaN');
  });
});

test.describe('what is machine learning lesson', () => {
  const url = '/topics/starter/what-is-ml/';

  test('predict a number: the answer follows the chosen input, and a click adds an example', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const readout = playground.locator('.playground-readout');
    await expect(readout).toHaveText('For the new input x = 5, the model predicts y = 4.68.');
    await playground.locator('#input-slider-input').fill('8');
    await expect(readout).toContainText('x = 8, the model predicts y = 6.99');

    const before = await playground.locator('.plot2d-box .plot-point').count();
    await clickInGraph(page, playground, 0.2, 0.1);
    await expect(playground.locator('.plot2d-box .plot-point')).toHaveCount(before + 1);
  });

  test('choose a group: the graph is coloured by group and the dragged point is sorted', async ({ page }) => {
    const playground = await openPlayground(page, url);
    await playground.getByLabel('Task', { exact: true }).selectOption('group');
    await expect(playground.locator('canvas.plot-heat')).toBeVisible();
    await expect(playground.locator('.playground-readout')).toContainText('The model puts it in that group.');
  });

  test('find groups: k-means can be played back and the number of groups changed', async ({ page }) => {
    const playground = await openPlayground(page, url);
    await playground.getByLabel('Task', { exact: true }).selectOption('clusters');
    const label = playground.locator('.playback-label');
    await expect(label).toHaveText('Step 6 of 6 · the groups no longer change');
    await playground.getByRole('button', { name: 'First', exact: true }).click();
    await expect(label).toHaveText('Step 0 of 6');
    await playground.locator('#groups-slider-input').fill('4');
    await expect(playground.locator('.plot2d-box .plot-point')).toHaveCount(36 + 4);
    await expect(playground).not.toContainText('NaN');
  });
});

test('NumPy basics: on a phone the five number boxes of an array stay in one row', async ({ page }) => {
  await page.setViewportSize({ width: 360, height: 740 });
  await page.goto('/topics/starter/numpy-basics/');
  const boxes = page.locator('.array-row').first().locator('input');
  await boxes.first().scrollIntoViewIfNeeded();
  const tops = await boxes.evaluateAll((inputs) => inputs.map((input) => Math.round(input.getBoundingClientRect().top)));
  expect(new Set(tops).size).toBe(1);
  const row = (await page.locator('.array-row').first().boundingBox())!;
  const last = (await boxes.last().boundingBox())!;
  expect(last.x + last.width).toBeLessThanOrEqual(row.x + row.width + 1);
});

test('a square graph stays square on a 1024 x 768 projector in classroom mode, so distances look right', async ({ page }) => {
  await page.setViewportSize({ width: 1024, height: 768 });
  await page.addInitScript(() => localStorage.setItem('mleasy-classroom', 'on'));
  for (const url of ['/topics/starter/what-is-ml/', '/topics/starter/vectors-and-matrices/']) {
    await page.goto(url);
    const box = page.locator('.plot-square .plot2d-box').first();
    await box.scrollIntoViewIfNeeded();
    const size = (await box.boundingBox())!;
    expect(Math.abs(size.width - size.height), url).toBeLessThanOrEqual(2);
    expect(size.height, url).toBeLessThanOrEqual(768 * 0.62);
  }
});

test('NumPy basics: a negative number can be typed into a box, key by key', async ({ page }) => {
  await page.goto('/topics/starter/numpy-basics/');
  const playground = page.locator('.playground').first();
  await playground.scrollIntoViewIfNeeded();
  await page.waitForSelector('.playground >> xpath=ancestor::astro-island[not(@ssr)]');
  const first = playground.getByLabel('a, position 0');
  await first.click();
  await first.press('Control+a');
  await first.press('Delete');
  await first.pressSequentially('-5');
  await expect(first).toHaveValue('-5');
  await expect(playground.locator('.playground-readout')).toContainText('[-3  5  7  8  7]');

  // leaving a box empty or half typed shows the number that is really used
  await first.press('Control+a');
  await first.press('Delete');
  await first.blur();
  await expect(first).toHaveValue('0');
  await expect(playground).not.toContainText('NaN');
});

test.describe('polynomial regression lesson', () => {
  const url = '/topics/regression/polynomial-regression/';

  test('the degree changes the curve, its formula and its loss', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const readout = playground.locator('.playground-readout');
    await expect(readout).toContainText('y = 3 + 0.214·x + 0.0058·x²');
    await expect(readout).toContainText('Loss of the curve: 11.8 · loss of a straight line: 34');
    await expect(readout).toContainText('For the new input 70, the curve predicts 46.6.');

    await playground.locator('#degree-slider-input').fill('1');
    await expect(readout).toContainText('y = −11.9 + 0.903·x');
    await expect(readout).toContainText('the curve predicts 51.3.');
  });

  test('a very flexible curve gives a wild answer outside the data, and the page says the input is outside', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const readout = playground.locator('.playground-readout');
    await playground.locator('#input-slider-input').fill('130');
    await expect(readout).toContainText('the curve predicts 130. This input lies outside the data');
    await playground.locator('#degree-slider-input').fill('10');
    await expect(readout).toContainText('the curve predicts -3300.');
    await expect(playground).not.toContainText('NaN');
    await expect(playground).not.toContainText('e+');
  });

  test('my own points: three clicks and degree 5 give a degree 2 curve, and the page says why', async ({ page }) => {
    const playground = await openPlayground(page, url);
    await playground.getByLabel('Data', { exact: true }).selectOption('own');
    await expect(playground.locator('.playground-message')).toContainText('Click on the graph to add points');
    await playground.locator('#degree-slider-input').fill('5');
    const dots = playground.locator('.plot2d-box .plot-point');
    const places = [[0.2, 0.7], [0.5, 0.3], [0.8, 0.6]];
    for (let i = 0; i < places.length; i++) {
      await clickInGraph(page, playground, places[i][0], places[i][1]);
      await expect(dots).toHaveCount(i + 2); // the clicked points so far, and the diamond of the prediction
    }
    await expect(playground.locator('.playground-message')).toHaveText('With 3 different x values the degree cannot be higher than 2, so degree 2 is used.');
    await expect(playground.locator('.plot2d-box .plot-point')).toHaveCount(3 + 1);
  });
});

test.describe('ridge, lasso and elastic net lesson', () => {
  const url = '/topics/regression/ridge-lasso/';

  test('a small ridge penalty calms the curve: the test loss falls from 852 to 12', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const readout = playground.locator('.playground-readout');
    await expect(readout).toContainText('Training loss: 2.03 · test loss: 12 (without a penalty: 0.677 and 852)');
    await expect(readout).toContainText('weights that are exactly 0: 0 of 9');

    await playground.getByLabel('Penalty', { exact: true }).selectOption('none');
    await expect(readout).toContainText('Training loss: 0.677 · test loss: 852');
    await expect(playground.locator('#alpha-slider-input')).toBeDisabled();
  });

  test('lasso sets weights to exactly 0, and the strongest penalty leaves a flat line', async ({ page }) => {
    const playground = await openPlayground(page, url);
    await playground.getByLabel('Penalty', { exact: true }).selectOption('lasso');
    await playground.locator('#alpha-slider-input').fill('0');
    await expect(playground.locator('.playground-readout')).toContainText('weights that are exactly 0: 7 of 9');
    await expect(playground.locator('.weight-list .is-zero')).toHaveCount(7);

    await playground.locator('#alpha-slider-input').fill('3');
    await expect(playground.locator('.playground-message')).toContainText('The model is now a flat line');
    await expect(playground).not.toContainText('NaN');
  });

  test('the diamond: lasso reaches a corner where one weight is exactly 0, ridge never does', async ({ page }) => {
    await page.goto(url);
    const playground = page.locator('.playground').nth(1);
    await playground.scrollIntoViewIfNeeded();
    await playground.locator('xpath=ancestor::astro-island[not(@ssr)]').waitFor();
    const readout = playground.locator('.playground-readout');
    await expect(readout).toContainText('w₁ = 1.7, w₂ = 0.3. Neither weight is 0.');
    await playground.locator('#shape-alpha-slider-input').fill('1');
    await expect(readout).toContainText('w₁ = 1, w₂ = 0. One weight is exactly 0.');
    await playground.getByLabel('Penalty', { exact: true }).selectOption('ridge');
    await expect(readout).toContainText('w₁ = 1, w₂ = 0.3. Neither weight is 0.');
  });
});

/** Opens a lesson and returns one of its playgrounds (0 is the first), once its scripts have loaded. */
async function openNthPlayground(page: Page, url: string, index: number): Promise<Locator> {
  await page.goto(url);
  const playground = page.locator('.playground').nth(index);
  await playground.scrollIntoViewIfNeeded();
  await playground.locator('xpath=ancestor::astro-island[not(@ssr)]').waitFor();
  await playground.locator('.plot2d-box').first().evaluate((el) => el.scrollIntoView({ block: 'center', behavior: 'instant' }));
  return playground;
}

test.describe('logistic regression lesson', () => {
  const url = '/topics/classification/logistic-regression/';

  test('the S-curve: the best values give the smallest loss, and the threshold changes who is called "pass"', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const readout = playground.locator('.playground-readout');
    await expect(readout).toContainText('Loss: 0.351 (the best possible: 0.122)');
    await expect(readout).toContainText('Right for 20 of 24 students');

    await playground.getByRole('button', { name: 'Use the best values' }).click();
    await expect(readout).toContainText('Loss: 0.122 (the best possible: 0.122)');
    await expect(readout).toContainText('Right for 23 of 24 students');

    await playground.locator('#threshold-slider-input').fill('0.95');
    await expect(readout).toContainText('Called "pass": 11 students (11 right, 0 wrong) · called "fail": 13 students (10 right, 3 wrong)');
  });

  test('two inputs: training can be played back, and the model gives a chance for the new point', async ({ page }) => {
    const playground = await openNthPlayground(page, url, 1);
    const label = playground.locator('.playback-label');
    await expect(label).toHaveText('Step 100 of 100 · loss = 0.142 · right for 95% of the points');
    await expect(playground.locator('canvas.plot-heat')).toBeVisible();
    await expect(playground.locator('.playground-readout')).toContainText('chance of group B (orange squares) = 56%');

    await playground.getByRole('button', { name: 'First', exact: true }).click();
    await expect(label).toHaveText('Step 0 of 100 · loss = 0.693 · right for 50% of the points');
    await expect(playground.locator('canvas.plot-heat')).toHaveCount(0); // no regions before the first step
  });

  test('the data row: another dataset, a clicked point of the chosen group, and the explanation for separable groups', async ({ page }) => {
    const playground = await openNthPlayground(page, url, 1);
    await playground.getByLabel('Data', { exact: true }).selectOption('blobs');
    await expect(playground.locator('.playground-message')).toContainText('A straight line separates the two groups perfectly');
    await expect(playground.locator('.playback-label')).toContainText('right for 100% of the points');

    const dots = playground.locator('.plot2d-box').first().locator('.plot-point');
    const before = await dots.count();
    await playground.getByLabel('A click adds a point to', { exact: true }).selectOption('1');
    await clickInGraph(page, playground, 0.08, 0.92); // bottom left: deep inside the area of group A
    await expect(dots).toHaveCount(before + 1);
    await expect(playground.locator('.playground-message[role="status"]')).toBeHidden(); // the groups are no longer separable
    await expect(playground).not.toContainText('NaN');
  });

  test('my own file: two input columns and a group column; three groups get an explanation; a file with one group is refused', async ({ page }) => {
    const playground = await openNthPlayground(page, url, 1);
    await playground.getByLabel('Data', { exact: true }).selectOption('csv');
    const file = playground.locator('input[type="file"]');

    const pets = 'weight,height,kind\n4,25,cat\n5,28,cat\n30,60,dog\n28,55,dog\n35,65,dog\n1,10,bird\n2,12,bird\n6,30,cat\n';
    await file.setInputFiles({ name: 'pets.csv', mimeType: 'text/csv', buffer: Buffer.from(pets) });
    await expect(playground.getByLabel('First input', { exact: true })).toHaveValue('weight');
    await expect(playground.getByLabel('Second input', { exact: true })).toHaveValue('height');
    await expect(playground.getByLabel('Group', { exact: true })).toHaveValue('kind');
    await expect(playground.locator('.playground-message')).toContainText('This file has 3 groups');
    await expect(playground.locator('.playground-message')).toContainText('"dog"');
    await expect(playground.locator('.plot2d-box').first().locator('.plot-point')).toHaveCount(8 + 1);
    await expect(playground.getByLabel('A click adds a point to', { exact: true }).locator('option')).toHaveCount(3);

    const oneGroup = 'a,b,kind\n1,2,cat\n3,4,cat\n5,6,cat\n';
    await file.setInputFiles({ name: 'one.csv', mimeType: 'text/csv', buffer: Buffer.from(oneGroup) });
    await expect(playground.locator('.csv-error')).toContainText('at least two different groups');
    await expect(playground.locator('.plot2d-box').first().locator('.plot-point')).toHaveCount(60 + 1); // back to the built-in data
    await expect(playground).not.toContainText('NaN');
  });
});

test.describe('softmax regression lesson', () => {
  const url = '/topics/classification/softmax-regression/';

  test('from scores to chances: the worked example, and only the differences between the scores count', async ({ page }) => {
    await page.goto(url);
    const playground = page.locator('.playground').first();
    await playground.scrollIntoViewIfNeeded();
    await playground.locator('xpath=ancestor::astro-island[not(@ssr)]').waitFor();
    const rows = playground.locator('tbody tr');
    await expect(rows.nth(0)).toContainText('66.5%');
    await expect(rows.nth(1)).toContainText('24.5%');
    await expect(rows.nth(2)).toContainText('9.0%');
    await expect(rows.nth(0)).toContainText('group A (highest)');

    await playground.locator('#score-slider-0-input').fill('3');
    await playground.locator('#score-slider-1-input').fill('2');
    await playground.locator('#score-slider-2-input').fill('1');
    await expect(rows.nth(0)).toContainText('66.5%');
    await expect(rows.nth(2)).toContainText('9.0%');

    await playground.locator('#score-slider-2-input').fill('5');
    await expect(rows.nth(2)).toContainText('group C (highest)');
    await expect(playground).not.toContainText('NaN');
  });

  test('three groups: the model gives a chance for every group, and training can be played back', async ({ page }) => {
    const playground = await openNthPlayground(page, url, 1);
    const label = playground.locator('.playback-label');
    await expect(label).toHaveText('Step 100 of 100 · loss = 0.123 · right for 95% of the points');
    await expect(playground.locator('.playground-readout')).toContainText(
      'group A (blue circles) 4% · group B (orange squares) 15% · group C (green triangles) 81%',
    );
    await expect(playground.locator('.playground-readout')).toContainText('The model puts it in group C (green triangles).');

    await playground.getByRole('button', { name: 'First', exact: true }).click();
    await expect(label).toHaveText('Step 0 of 100 · loss = 1.1 · right for 33% of the points');
    await expect(playground.locator('.playground-readout')).toContainText('group A (blue circles) 33% · group B (orange squares) 33% · group C (green triangles) 33%');
  });

  test('with data of two groups the model has two groups, and a click adds a point of the chosen group', async ({ page }) => {
    const playground = await openNthPlayground(page, url, 1);
    await expect(playground.getByLabel('A click adds a point to', { exact: true }).locator('option')).toHaveCount(3);
    await playground.getByLabel('Data', { exact: true }).selectOption('overlap');
    await expect(playground.getByLabel('A click adds a point to', { exact: true }).locator('option')).toHaveCount(2);
    await expect(playground.locator('.playground-readout')).not.toContainText('group C');

    const dots = playground.locator('.plot2d-box').first().locator('.plot-point');
    const before = await dots.count();
    await clickInGraph(page, playground, 0.3, 0.2); // away from the grey cross in the middle, which would be dragged instead
    await expect(dots).toHaveCount(before + 1);
    await expect(playground).not.toContainText('NaN');
  });
});

test.describe('k-nearest neighbours lesson', () => {
  const url = '/topics/classification/k-nearest-neighbours/';

  test('the new point shows the votes of its neighbours, and k changes them', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const readout = playground.locator('.playground-readout');
    await expect(readout).toContainText('The 5 nearest neighbours vote: group A (blue circles) 2 · group B (orange squares) 3');
    await expect(readout).toContainText('The new point is put in group B (orange squares).');
    await expect(readout).toContainText('Right for 97% of the data points.');
    await expect(playground.locator('canvas.plot-heat')).toBeVisible();

    await playground.locator('#k-slider-input').fill('1');
    await expect(readout).toContainText('The 1 nearest neighbour votes: group A (blue circles) 1 · group B (orange squares) 0');
    await expect(readout).toContainText('Right for 100% of the data points.');

    await playground.locator('#k-slider-input').fill('25');
    await expect(readout).toContainText('group A (blue circles) 13 · group B (orange squares) 12');
    await expect(readout).toContainText('Right for 85% of the data points.');
  });

  test('the kind of distance, weighted votes and three groups all work without broken numbers', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const readout = playground.locator('.playground-readout');
    await playground.getByLabel('Closer neighbours count more').check();
    await expect(readout).not.toContainText('group A (blue circles) 2 · group B (orange squares) 3'); // votes are now sums of 1 ÷ distance
    await playground.getByLabel('Distance', { exact: true }).selectOption('manhattan');
    await expect(playground).not.toContainText('NaN');

    await playground.getByLabel('Data', { exact: true }).selectOption('three');
    await expect(readout).toContainText('group C (green triangles)');
    await expect(playground).not.toContainText('NaN');
    await expect(playground).not.toContainText('Infinity');
  });

  test('a clicked point joins the data, and the new point can be asked again', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const dots = playground.locator('.plot2d-box').first().locator('.plot-point');
    const before = await dots.count();
    await clickInGraph(page, playground, 0.15, 0.15);
    await expect(dots).toHaveCount(before + 1);
    await expect(playground.locator('.playground-readout')).toContainText('nearest neighbours vote');
  });
});

test.describe('naive Bayes lesson', () => {
  const url = '/topics/classification/naive-bayes/';

  test('the two tables show what was learned and the calculation for the new point', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const learned = playground.locator('table').nth(0).locator('tbody tr');
    const calculation = playground.locator('table').nth(1).locator('tbody tr');
    await expect(learned).toHaveCount(2);
    await expect(learned.nth(0)).toContainText('3, 1.29');
    await expect(learned.nth(0)).toContainText('4.24, 1.48');
    await expect(calculation.nth(0)).toContainText('0.0927');
    await expect(calculation.nth(0)).toContainText('40%');
    await expect(calculation.nth(1)).toContainText('0.0162');
    await expect(calculation.nth(1)).toContainText('60%');
    const readout = playground.locator('.playground-readout');
    await expect(readout).toContainText('The new point is put in group B (orange squares).');
    await expect(readout).toContainText('The model is right for 95% of the data points.');
  });

  test('a ring is solved, four corners are not, and three groups give three rows', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const readout = playground.locator('.playground-readout');
    const data = playground.getByLabel('Data', { exact: true });
    await data.selectOption('circles');
    await expect(readout).toContainText('right for 100% of the data points');
    await data.selectOption('xor');
    await expect(readout).toContainText('right for 58% of the data points');
    await data.selectOption('three');
    await expect(playground.locator('table').nth(1).locator('tbody tr')).toHaveCount(3);
    await expect(playground).not.toContainText('NaN');
    await expect(playground).not.toContainText('e-');
  });

  test('a clicked point changes what the model learned', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const firstRow = playground.locator('table').nth(0).locator('tbody tr').nth(0);
    await expect(firstRow).toContainText('3, 1.29');
    await clickInGraph(page, playground, 0.9, 0.1); // far from group A: its centre and spread must change
    await expect(firstRow).not.toContainText('3, 1.29');
    await expect(playground.locator('.plot2d-box').first().locator('.plot-point')).toHaveCount(60 + 1 + 1);
  });
});

test.describe('support vector machines lesson', () => {
  const url = '/topics/classification/support-vector-machines/';

  test('the street: support vectors carry a ring, and C makes the street wider or narrower', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const readout = playground.locator('.playground-readout');
    await expect(readout).toContainText('Support vectors: 13 of 60 points · width of the street: 1.37');
    await expect(readout).toContainText('Right for 95% of the points.');
    await expect(playground.locator('.plot-ring')).toHaveCount(13);

    await playground.locator('#c-slider-input').fill('-2');
    await expect(readout).toContainText('Support vectors: 38 of 60 points · width of the street: 4.72');
    await expect(playground.locator('.plot-ring')).toHaveCount(38);

    await playground.locator('#c-slider-input').fill('2');
    await expect(readout).toContainText('Support vectors: 10 of 60 points · width of the street: 0.797');
  });

  test('a ring needs the curved border; gamma appears only for it', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const readout = playground.locator('.playground-readout');
    await playground.getByLabel('Data', { exact: true }).selectOption('circles');
    await expect(readout).toContainText('Right for 53% of the points.');
    await expect(playground.locator('#gamma-slider-input')).toHaveCount(0);

    await playground.getByLabel('Kind of border', { exact: true }).selectOption('rbf');
    await expect(readout).toContainText('Support vectors: 48 of 60 points');
    await expect(readout).toContainText('Right for 100% of the points.');
    await expect(readout).not.toContainText('width of the street');

    await playground.locator('#gamma-slider-input').fill('1');
    await expect(readout).toContainText('Support vectors: 59 of 60 points');
    await expect(playground).not.toContainText('NaN');
  });

  test('four corners with a straight border: the page says that the street is wider than the graph', async ({ page }) => {
    const playground = await openPlayground(page, url);
    await playground.getByLabel('Data', { exact: true }).selectOption('xor');
    await expect(playground.locator('.playground-readout')).toContainText('The street is wider than the whole graph');
    await expect(playground.locator('.playground-readout')).not.toContainText('width of the street:');
  });

  test('the lifting picture: a plane between the groups sorts every point right', async ({ page }) => {
    const playground = await openNthPlayground(page, url, 1);
    const readout = playground.locator('.playground-readout');
    await expect(readout).toContainText('Points on the right side of the plane: 50%');
    await playground.locator('#height-slider-input').fill('7.5');
    await expect(readout).toContainText('Points on the right side of the plane: 100%');
    await expect(readout).toContainText('a circle with a radius of 2.74');
  });
});

test.describe('fixes after the Milestone 3 review', () => {
  const pets = 'weight,height,kind\n4,25,cat\n5,28,cat\n30,60,dog\n28,55,dog\n35,65,dog\n6,30,cat\n';

  for (const [name, url, index] of [
    ['logistic regression', '/topics/classification/logistic-regression/', 1],
    ['softmax regression', '/topics/classification/softmax-regression/', 1],
    ['k-nearest neighbours', '/topics/classification/k-nearest-neighbours/', 0],
    ['naive Bayes', '/topics/classification/naive-bayes/', 0],
    ['support vector machines', '/topics/classification/support-vector-machines/', 0],
  ] as const) {
    test(`${name}: Reset also puts the data row back, with no file form left on the page`, async ({ page }) => {
      const playground = await openNthPlayground(page, url, index);
      const data = playground.getByLabel('Data', { exact: true });
      const builtIn = await data.inputValue();
      await data.selectOption('csv');
      await playground.locator('input[type="file"]').setInputFiles({ name: 'pets.csv', mimeType: 'text/csv', buffer: Buffer.from(pets) });
      await expect(playground.getByLabel('Group', { exact: true })).toHaveValue('kind');

      await playground.getByRole('button', { name: 'Reset', exact: true }).click();
      await expect(data).toHaveValue(builtIn);
      await expect(playground.locator('.csv-upload')).toHaveCount(0);
      await expect(playground.locator('input[type="file"]')).toHaveCount(0);
    });
  }

  test('polynomial regression: a file with repeated x values stays sane at degree 10', async ({ page }) => {
    const playground = await openPlayground(page, '/topics/regression/polynomial-regression/');
    await playground.getByLabel('Data', { exact: true }).selectOption('csv');
    const rows = ['hours,score', ...[1, 2, 3, 4, 5].flatMap((x) => [0, 1, 2, 3].map((k) => `${x},${40 + 8 * x + k}`))].join('\n');
    await playground.locator('input[type="file"]').setInputFiles({ name: 'hours.csv', mimeType: 'text/csv', buffer: Buffer.from(rows) });
    await playground.locator('#degree-slider-input').fill('10');
    await expect(playground.locator('.playground-message')).toHaveText('With 5 different x values the degree cannot be higher than 4, so degree 4 is used.');
    const readout = await playground.locator('.playground-readout').innerText();
    expect(readout).not.toMatch(/\d{9,}/); // no number with nine or more digits in a row
    expect(readout).not.toContain('NaN');
  });

  test('polynomial regression: the first clicked point gives a flat line, not a sentence about a formula that is too long', async ({ page }) => {
    const playground = await openPlayground(page, '/topics/regression/polynomial-regression/');
    await playground.getByLabel('Data', { exact: true }).selectOption('own');
    await clickInGraph(page, playground, 0.4, 0.4);
    const readout = playground.locator('.playground-readout');
    await expect(readout).toContainText('y = 6');
    await expect(readout).not.toContainText('too long to show');
  });
});

test.describe('decision tree lesson', () => {
  const url = '/topics/trees/decision-tree/';

  test('the tree is drawn as boxes, and the way of the new point is marked and spelled out', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const readout = playground.locator('.playground-readout');
    await expect(readout).toContainText('The tree has 5 questions and 6 leaves. It is right for 93% of the data points.');
    await expect(readout).toContainText('x₂ = 5 ≤ 4.6? No. x₁ = 5 ≤ 7.62? Yes. x₂ = 5 ≤ 6.47? Yes.');
    await expect(readout).toContainText('It ends in a leaf with 11 of group A, 4 of group B, so it is put in group A (blue circles).');

    const diagram = playground.locator('.tree-diagram').first();
    await expect(diagram.locator('.tree-node')).toHaveCount(11);
    await expect(diagram.locator('.tree-node.is-on-path')).toHaveCount(4);
    await expect(diagram.locator('.tree-node--leaf')).toHaveCount(6);
    await expect(diagram).toContainText('x₂ ≤ 4.6 ?');
  });

  test('depth 0 is one leaf with a message; depth 8 gets every training point right', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const readout = playground.locator('.playground-readout');
    await playground.locator('#depth-slider-input').fill('0');
    await expect(playground.locator('.playground-message[role="status"]')).toContainText('The tree has no question');
    await expect(readout).toContainText('The tree has 0 questions and 1 leaf. It is right for 50% of the data points.');
    await expect(playground.locator('.tree-diagram').first().locator('.tree-node')).toHaveCount(1);

    await playground.locator('#depth-slider-input').fill('8');
    await expect(readout).toContainText('It is right for 100% of the data points.');
    await playground.locator('#leaf-slider-input').fill('10');
    await expect(readout).toContainText('and 4 leaves');
    await expect(playground).not.toContainText('NaN');
  });

  test('other data and entropy work, and Reset brings back the first tree', async ({ page }) => {
    const playground = await openPlayground(page, url);
    await playground.getByLabel('Data', { exact: true }).selectOption('three');
    await expect(playground.locator('.playground-readout')).toContainText('group C');
    await playground.getByLabel('Measure of "mixed"', { exact: true }).selectOption('entropy');
    await expect(playground).not.toContainText('NaN');
    await playground.getByRole('button', { name: 'Reset', exact: true }).click();
    await expect(playground.locator('.playground-readout')).toContainText('The tree has 5 questions and 6 leaves.');
    await expect(playground.getByLabel('Data', { exact: true })).toHaveValue('moons');
  });

  test('a tree for numbers is a staircase: more depth, more steps', async ({ page }) => {
    const playground = await openNthPlayground(page, url, 1);
    const readout = playground.locator('.playground-readout');
    await expect(readout).toContainText('The tree has 4 leaves, so the line has 4 steps. Loss on these points: 13.5');
    await playground.locator('#number-depth-slider-input').fill('0');
    await expect(readout).toContainText('The tree has 1 leaf, so the line has 1 step. Loss on these points: 93.8');
    await playground.locator('#number-depth-slider-input').fill('6');
    await expect(readout).toContainText('31 leaves');
    await expect(playground.locator('.tree-diagram')).toHaveCount(0); // too many boxes to draw
  });

  test('on a phone the tree diagram scrolls inside its own box and does not widen the page', async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    const playground = await openPlayground(page, url);
    await playground.locator('#depth-slider-input').fill('8');
    const widths = await page.evaluate(() => ({ page: document.documentElement.scrollWidth, screen: document.documentElement.clientWidth }));
    expect(widths.page).toBeLessThanOrEqual(widths.screen);
    const diagram = playground.locator('.tree-diagram').first();
    const inner = await diagram.evaluate((element) => ({ scroll: element.scrollWidth, box: element.clientWidth }));
    expect(inner.scroll).toBeGreaterThan(inner.box); // wider than its box: it scrolls there
  });
});

test.describe('bagging and random forest lesson', () => {
  const url = '/topics/trees/random-forest/';

  test('the trees vote for the new point, and more trees give a steadier answer', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const readout = playground.locator('.playground-readout');
    await expect(readout).toContainText('25 trees vote: group A (blue circles) 14 · group B (orange squares) 11');
    await expect(readout).toContainText('The new point is put in group A (blue circles).');
    await expect(readout).toContainText('Right for 100% of the data points · out-of-bag score: 88%');

    await playground.locator('#trees-slider-input').fill('1');
    await expect(readout).toContainText('1 tree votes: group A (blue circles) 1 · group B (orange squares) 0');
    await expect(readout).toContainText('Right for 97% of the data points');

    await playground.locator('#trees-slider-input').fill('100');
    await expect(readout).toContainText('100 trees vote: group A (blue circles) 54 · group B (orange squares) 46');
    await expect(readout).toContainText('out-of-bag score: 93%');
  });

  test('single trees are shown as small pictures, as many as there are trees but at most six', async ({ page }) => {
    const playground = await openPlayground(page, url);
    await expect(playground.locator('.region-thumb canvas')).toHaveCount(6);
    await playground.locator('#trees-slider-input').fill('2');
    await expect(playground.locator('.region-thumb canvas')).toHaveCount(2);
    await expect(playground.getByRole('heading', { name: 'The first 2 trees alone' })).toBeVisible();
  });

  test('new random trees change the votes; plain bagging and small trees work; Reset brings everything back', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const readout = playground.locator('.playground-readout');
    await playground.getByRole('button', { name: 'New random trees' }).click();
    await expect(readout).toContainText('25 trees vote: group A (blue circles) 19 · group B (orange squares) 6');

    await playground.getByLabel('Inputs a tree may look at for each question', { exact: true }).selectOption('2');
    await playground.locator('#forest-depth-slider-input').fill('1');
    await expect(playground).not.toContainText('NaN');

    await playground.getByRole('button', { name: 'Reset', exact: true }).click();
    await expect(readout).toContainText('25 trees vote: group A (blue circles) 14 · group B (orange squares) 11');
  });
});

test.describe('AdaBoost lesson', () => {
  const url = '/topics/trees/adaboost/';

  test('the rounds can be stepped through: equal weights first, then one stump after the other', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const label = playground.locator('.playback-label');
    await expect(label).toHaveText('Round 10 of 10 · the stumps so far are right for 98% of the points');
    await expect(playground.locator('.optimizer-table tbody tr')).toHaveCount(10);
    await expect(playground.locator('.optimizer-table tbody tr').first()).toContainText('x₂ ≤ 4.6 ?');
    await expect(playground.locator('.optimizer-table tbody tr').first()).toContainText('0.867');

    await playground.getByRole('button', { name: 'First', exact: true }).click();
    await expect(label).toHaveText('Before the first round: every point has the same weight');
    await expect(playground.locator('.optimizer-table')).toHaveCount(0);

    await playground.getByRole('button', { name: 'Next', exact: true }).click();
    await expect(label).toHaveText('Round 1 of 10 · the stumps so far are right for 85% of the points');
    await expect(playground.locator('.optimizer-table tbody tr')).toHaveCount(1);
  });

  test('more rounds get every training point right, and the table keeps to the last ten stumps', async ({ page }) => {
    const playground = await openPlayground(page, url);
    await playground.locator('#rounds-slider-input').fill('20');
    await expect(playground.locator('.playback-label')).toHaveText('Round 20 of 20 · the stumps so far are right for 100% of the points');
    await expect(playground.getByRole('heading', { name: 'The stumps so far (the last 10)' })).toBeVisible();
    await expect(playground.locator('.optimizer-table tbody tr')).toHaveCount(10);
    await expect(playground).not.toContainText('NaN');
  });

  test('groups that one question separates stop boosting after one round; Reset brings the half moons back', async ({ page }) => {
    const playground = await openPlayground(page, url);
    await playground.getByLabel('Data', { exact: true }).selectOption('blobs');
    await expect(playground.locator('.playground-message')).toContainText('made no mistake on the weighted points, so boosting stopped');
    await expect(playground.locator('.playback-label')).toHaveText('Round 1 of 1 · the stumps so far are right for 100% of the points');

    await playground.getByRole('button', { name: 'Reset', exact: true }).click();
    await expect(playground.locator('.playback-label')).toHaveText('Round 10 of 10 · the stumps so far are right for 98% of the points');
    await expect(playground.locator('.playground-message[role="status"]')).toBeHidden();
  });
});

test.describe('gradient boosting lesson', () => {
  const url = '/topics/trees/gradient-boosting/';

  test('the trees can be stepped through: the mean first, then one small tree after the other', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const label = playground.locator('.playback-label');
    const readout = playground.locator('.playground-readout');
    await expect(label).toHaveText('After 100 trees of 100');
    await expect(readout).toContainText('Training loss: 0.203 · test loss: 23');
    await expect(readout).toContainText('The test loss is lowest with 40 trees (20.5).');

    await playground.getByRole('button', { name: 'First', exact: true }).click();
    await expect(label).toHaveText('Before the first tree: the model is the mean of the answers');
    await expect(readout).toContainText('Training loss: 100 · test loss: 82.4');
    await expect(playground.getByRole('heading', { name: 'The errors of the start value' })).toBeVisible();

    await playground.getByRole('button', { name: 'Next', exact: true }).click();
    await expect(label).toHaveText('After 1 tree of 100');
    await expect(readout).toContainText('Training loss: 83.1 · test loss: 70');
    await expect(playground.getByRole('heading', { name: 'The errors that were left before tree 1' })).toBeVisible();
  });

  test('the learning rate at both ends: too small is still falling, too big is best after two trees', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const readout = playground.locator('.playground-readout');
    await playground.locator('#boost-rate-slider-input').fill('0.01');
    await expect(readout).toContainText('The test loss is lowest with 100 trees (31.3). It was still falling at the last tree');
    await playground.locator('#boost-rate-slider-input').fill('1');
    await expect(readout).toContainText('The test loss is lowest with 2 trees (25.8).');
    await playground.locator('#boost-depth-slider-input').fill('4');
    await expect(playground).not.toContainText('NaN');
  });

  test('a click adds a training point and Reset takes it away again', async ({ page }) => {
    const playground = await openPlayground(page, url);
    await clickInGraph(page, playground, 0.5, 0.1);
    await expect(playground.locator('.plot-point--added')).toHaveCount(1);
    await playground.getByRole('button', { name: 'Reset', exact: true }).click();
    await expect(playground.locator('.plot-point--added')).toHaveCount(0);
    await expect(playground.locator('.playground-readout')).toContainText('The test loss is lowest with 40 trees (20.5).');
  });

  test('the 3D picture adds up more or fewer trees', async ({ page }) => {
    await page.goto(url);
    const playground = page.locator('.playground').nth(1); // a 3D graph only, so the helper that looks for a 2D graph does not fit
    await playground.scrollIntoViewIfNeeded();
    await playground.locator('xpath=ancestor::astro-island[not(@ssr)]').waitFor();
    const readout = playground.locator('.playground-readout');
    await expect(readout).toContainText('5 trees added up · loss: 81600');
    await playground.locator('#surface-trees-slider-input').fill('0');
    await expect(readout).toContainText('0 trees added up · loss: 784000');
    await playground.locator('#surface-trees-slider-input').fill('50');
    await expect(readout).toContainText('50 trees added up · loss: 2600');
  });
});

test.describe('XGBoost and LightGBM lesson', () => {
  const url = '/topics/trees/xgboost-lightgbm/';

  test('lambda and gamma brake the overfitting of plain gradient boosting', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const readout = playground.locator('.playground-readout');
    await expect(readout).toContainText('test loss: 25.9');
    await expect(readout).toContainText('The test loss is lowest with 7 trees (20.9).');
    await expect(readout).toContainText('All the trees together have 656 leaves. 0 trees ask no question at all.');
    await expect(readout).toContainText('Plain gradient boosting (lambda 0, gamma 0): 661 leaves, and a test loss of 26.1 after 100 trees.');

    await playground.locator('#gamma-slider-input').fill('10');
    await expect(readout).toContainText('test loss: 21.3');
    await expect(readout).toContainText('All the trees together have 132 leaves. 89 trees ask no question at all.');

    await playground.getByRole('button', { name: 'Reset', exact: true }).click();
    await playground.locator('#lambda-slider-input').fill('20');
    await expect(readout).toContainText('test loss: 21.8');

    await playground.locator('#lambda-slider-input').fill('0');
    await expect(readout).toContainText('test loss: 26.1');
    await expect(readout).toContainText('All the trees together have 661 leaves.');
  });

  test('the trees can be stepped through, and extreme settings give no broken numbers', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const label = playground.locator('.playback-label');
    await expect(label).toHaveText('After 100 trees of 100');
    await playground.getByRole('button', { name: 'First', exact: true }).click();
    await expect(label).toHaveText('Before the first tree: the model is the mean of the answers');
    await expect(playground.locator('.playground-readout')).toContainText('Training loss: 100 · test loss: 82.4');

    await playground.locator('#gamma-slider-input').fill('100');
    await playground.locator('#lambda-slider-input').fill('20');
    await playground.locator('#xgb-depth-slider-input').fill('4');
    await expect(label).toHaveText('After 100 trees of 100');
    await expect(playground).not.toContainText('NaN');
  });

  test('the search with bins tries fewer places, and with as many bins as points it is the exact search', async ({ page }) => {
    const playground = await openNthPlayground(page, url, 1);
    const readout = playground.locator('.playground-readout');
    await expect(readout).toContainText('8 bins: 7 places are tried instead of 29.');
    await expect(readout).toContainText('Best place found: x ≤ 2.07 (gain 2120)');
    await expect(readout).toContainText('The exact search finds: x ≤ 2.21 (gain 2270)');

    await playground.locator('#bins-slider-input').fill('30');
    await expect(readout).toContainText('30 bins: 29 places are tried instead of 29.');
    await expect(readout).toContainText('Best place found: x ≤ 2.21 (gain 2270)');

    await playground.locator('#bins-slider-input').fill('2');
    await expect(readout).toContainText('2 bins: 1 place is tried instead of 29.');
  });
});

test.describe('k-means lesson', () => {
  const url = '/topics/unsupervised/k-means/';

  test('the run can be stepped through: centres placed, points assigned, centres moved, finished', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const label = playground.locator('.playback-label');
    const readout = playground.locator('.playground-readout');
    await expect(label).toHaveText('Step 3 of 3 · Finished: no point changed its group.');
    await expect(readout).toContainText('Inertia: 78.4 · points in the groups: 30, 30, 30');
    await expect(readout).toContainText('The best of several starts reaches an inertia of 78.4.');

    await playground.getByRole('button', { name: 'First', exact: true }).click();
    await expect(label).toHaveText('Step 0 of 3 · Start: the centres are placed. No point has a group yet.');
    await expect(readout).toContainText('Inertia: 177 · points in the groups: none yet');

    await playground.getByRole('button', { name: 'Next', exact: true }).click();
    await expect(label).toHaveText('Step 1 of 3 · Every point goes to its closest centre.');
    await playground.getByRole('button', { name: 'Next', exact: true }).click();
    await expect(label).toHaveText('Step 2 of 3 · Every centre moves to the middle of its points.');
    await expect(readout).toContainText('Inertia: 78.4');
  });

  test('an unlucky start gets stuck and the page says so; the careful start and Reset bring the good answer back', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const readout = playground.locator('.playground-readout');
    const newStart = playground.getByRole('button', { name: 'New random start' });
    await newStart.click();
    await newStart.click();
    await expect(readout).toContainText('Inertia: 78.4');
    await newStart.click();
    await expect(readout).toContainText('Inertia: 511 · points in the groups: 13, 60, 17');
    await expect(readout).toContainText('This start ends in a worse answer. Other starts reach an inertia of 78.4.');

    await playground.getByLabel('First centres', { exact: true }).selectOption('plusplus');
    await expect(readout).toContainText('Inertia: 78.4 · points in the groups: 30, 30, 30');

    await newStart.click();
    await playground.getByRole('button', { name: 'Reset', exact: true }).click();
    await expect(playground.locator('.playback-label')).toHaveText('Step 3 of 3 · Finished: no point changed its group.');
    await expect(playground.getByLabel('First centres', { exact: true })).toHaveValue('random');
  });

  test('other numbers of groups and other data work without broken numbers', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const readout = playground.locator('.playground-readout');
    await playground.locator('#k-slider-input').fill('2');
    await expect(readout).toContainText('Inertia: 518 · points in the groups: 60, 30');
    await playground.locator('#k-slider-input').fill('6');
    await playground.getByLabel('Data', { exact: true }).selectOption('rings');
    await expect(playground.locator('.playback-label')).toContainText('Finished');
    await playground.locator('#k-slider-input').fill('1');
    await expect(readout).toContainText('points in the groups: 100');
    await expect(playground).not.toContainText('NaN');
  });
});

test.describe('after the Milestone 4 review', () => {
  test('the tree diagram can be reached with the keyboard, so a wide tree can be scrolled', async ({ page }) => {
    const playground = await openPlayground(page, '/topics/trees/decision-tree/');
    await expect(playground.locator('.tree-diagram').first()).toHaveAttribute('tabindex', '0');
  });

  test('a tree without a question on two equally big groups does not speak of "the biggest group"', async ({ page }) => {
    const playground = await openPlayground(page, '/topics/trees/decision-tree/');
    await playground.locator('#depth-slider-input').fill('0');
    await expect(playground.locator('.playground-message')).toContainText('The biggest groups are equally big');
  });

  test('a quiz shows the right answer where the fixed shuffle puts it, and marks it when it is picked', async ({ page }) => {
    await page.goto('/topics/trees/adaboost/');
    const first = page.locator('.quiz > li').first();
    await first.scrollIntoViewIfNeeded();
    await page.waitForSelector('astro-island[component-url*="Quiz"]:not([ssr])');
    await expect(first.locator('.quiz-options button')).toHaveCount(4);
    await first.getByRole('button', { name: /In a forest the trees are grown independently/ }).click();
    await expect(first.locator('.quiz-why')).toContainText('Correct.');
    await expect(first.locator('.quiz-options button[data-state="right"]')).toHaveCount(1);
  });
});

test.describe('hierarchical clustering lesson', () => {
  const url = '/topics/unsupervised/hierarchical-clustering/';

  test('the joins can be played back from "every point alone", and the readout shows the jump before the next join', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const label = playground.locator('.playback-label');
    const readout = playground.locator('.playground-readout');
    await expect(label).toHaveText('Join 87 of 89 · 3 clusters left · The two closest clusters were joined (distance 1.78).');
    await expect(readout).toContainText('3 clusters · points in the biggest ones: 30, 30, 30');
    await expect(readout).toContainText('Last join at a distance of 1.78 · the next join would be at 5.51');
    await expect(playground.getByRole('heading', { name: 'The tree of joins (dendrogram)' })).toBeVisible();

    await playground.getByRole('button', { name: 'First', exact: true }).click();
    await expect(label).toHaveText('Join 0 of 89 · 90 clusters left · Every point is its own cluster. No join has been made.');
    await expect(readout).toContainText('No join yet · the next join would be at 0.0212');

    await playground.getByRole('button', { name: 'Last', exact: true }).click();
    await expect(label).toHaveText('Join 89 of 89 · 1 cluster left · All the points are in one cluster.');
    await expect(readout).toContainText('1 cluster · points in the biggest ones: 90');
  });

  test('the cut and the linkage change the clusters; single linkage finds the two half moons', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const readout = playground.locator('.playground-readout');
    const linkage = playground.getByLabel('Distance between two clusters (linkage)', { exact: true });
    await playground.locator('#clusters-slider-input').fill('2');
    await expect(readout).toContainText('2 clusters · points in the biggest ones: 60, 30');

    await playground.getByLabel('Data', { exact: true }).selectOption('moons');
    await expect(readout).toContainText('points in the biggest ones: 62, 38');
    await linkage.selectOption('single');
    await expect(readout).toContainText('points in the biggest ones: 50, 50');
    await linkage.selectOption('ward');
    await expect(readout).toContainText('points in the biggest ones: 54, 46');
    await expect(playground).not.toContainText('NaN');

    await playground.getByRole('button', { name: 'Reset', exact: true }).click();
    await expect(readout).toContainText('3 clusters · points in the biggest ones: 30, 30, 30');
    await expect(linkage).toHaveValue('average');
  });
});

test.describe('DBSCAN lesson', () => {
  const url = '/topics/unsupervised/dbscan/';

  test('the two half moons are two clusters, and the growth of a cluster can be stepped through', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const label = playground.locator('.playback-label');
    const readout = playground.locator('.playground-readout');
    await expect(label).toHaveText('Step 100 of 100 · Finished: 2 clusters, 0 noise points.');
    await expect(readout).toContainText('2 clusters · points in them: 50, 50 · 0 noise points');
    await expect(readout).toContainText('99 core points · 1 border point (with a ring)');
    await expect(readout).toContainText('Inside the circle around the diamond: 2 points. A point at that place would not be a core point.');

    await playground.getByRole('button', { name: 'First', exact: true }).click();
    await expect(label).toHaveText('Step 0 of 100 · No point has a cluster yet.');
    await playground.getByRole('button', { name: 'Next', exact: true }).click();
    await expect(label).toHaveText('Step 1 of 100 · A new cluster starts at a core point (cluster 1).');
    await playground.getByRole('button', { name: 'Next', exact: true }).click();
    await expect(label).toHaveText('Step 2 of 100 · A point within the radius of a core point joins cluster 1.');
  });

  test('the radius at both ends: pieces and noise when it is small, one cluster when it is big', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const readout = playground.locator('.playground-readout');
    await playground.locator('#eps-slider-input').fill('0.7');
    await expect(readout).toContainText('5 clusters · points in them: 39, 37, 6, 7, 5 · 6 noise points');
    await playground.locator('#eps-slider-input').fill('0.1');
    await expect(readout).toContainText('0 clusters · 100 noise points');
    await expect(playground.locator('.playground-message')).toContainText('everything is noise');
    await playground.locator('#eps-slider-input').fill('3');
    await expect(readout).toContainText('1 cluster · points in them: 100 · 0 noise points');
    await playground.locator('#min-points-slider-input').fill('15');
    await playground.locator('#min-points-slider-input').fill('1');
    await expect(playground).not.toContainText('NaN');
  });

  test('strange points become noise; Reset brings the moons back', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const readout = playground.locator('.playground-readout');
    await playground.locator('#eps-slider-input').fill('1');
    await playground.getByLabel('Data', { exact: true }).selectOption('withOutliers');
    await expect(readout).toContainText('2 clusters · points in them: 36, 36 · 8 noise points');
    await playground.getByRole('button', { name: 'Reset', exact: true }).click();
    await expect(readout).toContainText('2 clusters · points in them: 50, 50 · 0 noise points');
    await expect(playground.locator('.playground-message[role="status"]')).toBeHidden();
  });
});

test.describe('Gaussian mixtures lesson', () => {
  const url = '/topics/unsupervised/gaussian-mixtures/';

  test('two long groups get one bell each, a place between them is shared, and the steps can be played back', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const label = playground.locator('.playback-label');
    const readout = playground.locator('.playground-readout');
    await expect(label).toHaveText('Step 108 of 108 · Finished: another round would change almost nothing.');
    await expect(readout).toContainText('Shares of the bells: blue bell 50% · orange bell 50%');
    await expect(readout).toContainText('The diamond belongs to: blue bell 52% · orange bell 48%');
    await expect(readout).toContainText('Points with a ring (no bell above 90%): 0');
    await expect(readout).toContainText(/log-likelihood: [−-]3\.27/);

    await playground.getByRole('button', { name: 'First', exact: true }).click();
    await expect(label).toHaveText('Step 0 of 108 · Start: round bells on points of the data, with equal shares.');
    await playground.getByRole('button', { name: 'Next', exact: true }).click();
    await expect(label).toHaveText('Step 1 of 108 · E step: every point is shared out between the bells.');
    await expect(readout).toContainText('Points with a ring (no bell above 90%): 19');
    await playground.getByRole('button', { name: 'Next', exact: true }).click();
    await expect(label).toHaveText('Step 2 of 108 · M step: every bell is fitted to its share of the points.');
  });

  test('other numbers of bells, the k-means tint and hard shapes work; Reset restores everything', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const readout = playground.locator('.playground-readout');
    const tint = playground.getByLabel('Pale colours show', { exact: true });
    await playground.locator('#bells-slider-input').fill('1');
    await expect(readout).toContainText('Shares of the bells: blue bell 100%');
    await playground.locator('#bells-slider-input').fill('3');
    await expect(readout).toContainText('Points with a ring (no bell above 90%): 22');
    await tint.selectOption('kmeans');
    await tint.selectOption('none');
    await playground.locator('#bells-slider-input').fill('5');
    await playground.getByLabel('Data', { exact: true }).selectOption('rings');
    await expect(playground.locator('.playback-label')).toContainText('Finished');
    await playground.locator('#bells-slider-input').fill('2'); // two bells cannot describe a ring: the run uses all its rounds
    await expect(playground.locator('.playback-label')).toContainText('Stopped after 100 rounds.');
    await playground.getByRole('button', { name: 'New random start' }).click();
    await expect(playground).not.toContainText('NaN');

    await playground.getByRole('button', { name: 'Reset', exact: true }).click();
    await expect(readout).toContainText('Shares of the bells: blue bell 50% · orange bell 50%');
    await expect(tint).toHaveValue('mixture');
    await expect(playground.locator('.surface3d')).toHaveCount(1);
  });
});

test.describe('PCA lesson', () => {
  const url = '/topics/unsupervised/pca/';

  test('turning the line changes the share of the spread that is kept; the button finds the best direction', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const readout = playground.locator('.playground-readout');
    await expect(readout).toContainText('The line at 0° keeps 60.5% of the spread (5.81 of 9.6) and loses 3.79.');
    await expect(readout).toContainText('The best direction is 38.6°. It keeps 97.5%.');

    await playground.locator('#angle-slider-input').fill('129');
    await expect(readout).toContainText('The line at 129° keeps 2.5% of the spread');
    await playground.getByRole('button', { name: 'Turn the line to the best direction' }).click();
    await expect(readout).toContainText('The line at 39° keeps 97.5% of the spread');
  });

  test('round data has no good single direction; Reset brings the level line and the first data back', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const readout = playground.locator('.playground-readout');
    await playground.getByLabel('Data', { exact: true }).selectOption('blobs');
    await expect(readout).toContainText('It keeps 52.0%.');
    await playground.locator('#angle-slider-input').fill('180');
    await playground.getByLabel('Data', { exact: true }).selectOption('rings');
    await expect(playground).not.toContainText('NaN');
    await playground.getByRole('button', { name: 'Reset', exact: true }).click();
    await expect(readout).toContainText('The line at 0° keeps 60.5% of the spread');
  });

  test('three inputs kept as one, two or three numbers', async ({ page }) => {
    const playground = await openNthPlayground(page, url, 1);
    const readout = playground.locator('.playground-readout');
    await expect(readout).toContainText('2 of 3 directions kept: 99.1% of the spread');
    await expect(readout).toContainText('Mean squared distance between a point and its rebuilt copy: 0.0447');
    await playground.locator('#kept-slider-input').fill('1');
    await expect(readout).toContainText('1 of 3 directions kept: 79.9% of the spread');
    await expect(readout).toContainText('rebuilt copy: 0.974');
    await playground.locator('#kept-slider-input').fill('3');
    await expect(readout).toContainText('3 of 3 directions kept: 100.0% of the spread');
    await expect(playground).not.toContainText('NaN');
  });
});

test.describe('anomaly detection lesson', () => {
  const url = '/topics/unsupervised/anomaly-detection/';

  test('one bell flags the points far from the mean and finds seven of the eight planted points', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const readout = playground.locator('.playground-readout');
    await expect(readout).toContainText('8 of 80 points flagged (score 1.71 or more)');
    await expect(readout).toContainText('Of the 8 planted strange points, 7 are flagged.');
    await expect(readout).toContainText('Score at the diamond: 0.144 spreads from the mean');

    await playground.locator('#share-slider-input').fill('0.05');
    await expect(readout).toContainText('4 of 80 points flagged');
    await expect(readout).toContainText('Of the 8 planted strange points, 4 are flagged.');
    await playground.locator('#share-slider-input').fill('0');
    await expect(readout).toContainText('0 of 80 points flagged');
    await playground.locator('#share-slider-input').fill('0.3');
    await expect(readout).toContainText('24 of 80 points flagged');
  });

  test('the isolation forest shows the cuts of one tree around the diamond; other trees and new trees can be asked for', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const readout = playground.locator('.playground-readout');
    await expect(playground.getByRole('button', { name: 'Another tree' })).toHaveCount(0); // only for the forest
    await playground.getByLabel('Method', { exact: true }).selectOption('isolation');
    await expect(readout).toContainText('Of the 8 planted strange points, 7 are flagged.');
    await expect(readout).toContainText('Score at the diamond: 0.485 (near 1 = strange, below 0.5 = normal)');
    await expect(readout).toContainText('In tree 1 the cuts stop after 6, the limit of a tree.');
    await expect(readout).toContainText(/points are still in the box around the diamond, so this tree counts as [0-9.]+ cuts\. Over all 100 trees: 7\.8 cuts on average\. A usual point needs about 7\.47\./);

    await playground.getByRole('button', { name: 'Another tree' }).click();
    await expect(readout).toContainText('In tree 2 the diamond is alone after 5 cuts. Over all 100 trees: 7.8 cuts on average.');
    await playground.getByRole('button', { name: 'New random trees' }).click();
    await expect(readout).toContainText(/In tree 1 (the diamond is alone after|the cuts stop after)/);
  });

  test('other data works without broken numbers; Reset brings back the first method and data', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const readout = playground.locator('.playground-readout');
    await playground.getByLabel('Data', { exact: true }).selectOption('moons');
    await expect(readout).toContainText('10 of 100 points flagged');
    await expect(readout).not.toContainText('planted');
    await playground.getByLabel('Method', { exact: true }).selectOption('isolation');
    await playground.getByLabel('Data', { exact: true }).selectOption('rings');
    await expect(playground).not.toContainText('NaN');
    await playground.getByRole('button', { name: 'Reset', exact: true }).click();
    await expect(readout).toContainText('8 of 80 points flagged (score 1.71 or more)');
    await expect(playground.getByLabel('Method', { exact: true })).toHaveValue('spreads');
  });
});

test.describe('t-SNE and UMAP lesson', () => {
  const url = '/topics/unsupervised/tsne-umap/';

  test('the picture keeps more neighbours than PCA, and its forming can be played back', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const label = playground.locator('.playback-label');
    const readout = playground.locator('.playground-readout');
    await expect(label).toHaveText('Iteration 500 of 500 · Finished. Points that were close in the data lie close in the picture.');
    // t-SNE amplifies tiny rounding differences between JavaScript engines, so its score is checked as a range
    await expect(readout).toContainText(/Neighbour score of this picture: 0\.9[89] /);
    await expect(readout).toContainText('Neighbour score of the PCA picture below: 0.91 (its two directions hold 41.5% of the spread)');

    await playground.getByRole('button', { name: 'First', exact: true }).click();
    await expect(label).toHaveText('Iteration 0 of 500 · The start: all the points lie in one tiny random dot.');
    await playground.getByRole('button', { name: 'Next', exact: true }).click();
    await expect(label).toHaveText('Iteration 10 of 500 · First phase: neighbours pull each other strongly, so that groups form.');
  });

  test('the perplexity, a new start and the other data change the picture; Reset brings the digits back', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const readout = playground.locator('.playground-readout');
    await playground.locator('#perplexity-slider-input').fill('2');
    await expect(readout).toContainText(/Neighbour score of this picture: 0\.(8[89]|9[0-6]) /);
    await playground.locator('#perplexity-slider-input').fill('45');
    await expect(readout).toContainText(/Neighbour score of this picture: 0\.9[89] /);
    await playground.getByRole('button', { name: 'New random start' }).click();
    await expect(playground).not.toContainText('NaN');

    await playground.getByRole('button', { name: 'Reset', exact: true }).click();
    await playground.getByLabel('Data', { exact: true }).selectOption('groups8');
    await expect(readout).toContainText(/Neighbour score of this picture: 0\.9[5-8] /);
    await expect(readout).toContainText('PCA picture below: 0.92 (its two directions hold 90.9% of the spread)');
    await playground.getByRole('button', { name: 'Reset', exact: true }).click();
    await expect(readout).toContainText(/Neighbour score of this picture: 0\.9[89] /);
    await expect(playground.getByLabel('Data', { exact: true })).toHaveValue('digits');
  });

  test('the UMAP code is shown without an output, and the page says that it was not run', async ({ page }) => {
    await page.goto(url);
    const block = page.locator('.code-block', { hasText: 'umap_example.py' });
    await expect(block).toHaveCount(1);
    await expect(block.locator('.code-output')).toHaveCount(0);
    await expect(page.locator('main')).toContainText('This example was not run for this page');
  });
});

test.describe('Milestone 5 review fixes', () => {
  const base = '/topics/unsupervised/';
  const twoColumns = ['height,weight', ...Array.from({ length: 12 }, (_, i) => `${150 + 3 * i},${50 + ((i * 7) % 11) * 2}`)].join('\n');

  for (const slug of ['k-means', 'hierarchical-clustering', 'dbscan', 'gaussian-mixtures', 'pca', 'anomaly-detection']) {
    test(`${slug}: a file with two columns of numbers is used and stretched; Reset puts the data row back`, async ({ page }) => {
      const playground = await openPlayground(page, `${base}${slug}/`);
      const data = playground.getByLabel('Data', { exact: true });
      const builtIn = await data.inputValue();
      await data.selectOption('csv');
      await playground.locator('input[type="file"]').setInputFiles({ name: 'people.csv', mimeType: 'text/csv', buffer: Buffer.from(twoColumns) });
      await expect(playground.getByLabel('First input', { exact: true })).toHaveValue('height');
      await expect(playground.getByLabel('Second input', { exact: true })).toHaveValue('weight');
      await expect(playground.locator('.playground-note').filter({ hasText: 'stretched to the same range, 1 to 9' })).toHaveCount(1);
      await expect(playground).not.toContainText('NaN');

      await playground.getByRole('button', { name: 'Reset', exact: true }).click();
      await expect(data).toHaveValue(builtIn);
      await expect(playground.locator('.csv-upload')).toHaveCount(0);
      await expect(playground.locator('input[type="file"]')).toHaveCount(0);
      await expect(playground.locator('.playground-note').filter({ hasText: 'stretched to the same range' })).toHaveCount(0);
    });
  }

  test('k-means: a long file is thinned to 200 points, and the page says so', async ({ page }) => {
    const playground = await openPlayground(page, `${base}k-means/`);
    await playground.getByLabel('Data', { exact: true }).selectOption('csv');
    const long = ['a,b', ...Array.from({ length: 500 }, (_, i) => `${i % 23},${(i * 7) % 31}`)].join('\n');
    await playground.locator('input[type="file"]').setInputFiles({ name: 'long.csv', mimeType: 'text/csv', buffer: Buffer.from(long) });
    await expect(playground.locator('.playground-note').filter({ hasText: 'This graph uses 200 of the rows, taken evenly from the whole file.' })).toHaveCount(1);
    await expect(playground).not.toContainText('NaN');
  });

  test('hierarchical clustering: a click adds a point, and Reset while the playback runs stops it at the start picture', async ({ page }) => {
    const playground = await openPlayground(page, `${base}hierarchical-clustering/`);
    const label = playground.locator('.playback-label');
    await expect(label).toContainText('Join 87 of 89 · 3 clusters left');
    await clickInGraph(page, playground, 0.5, 0.5);
    await expect(label).toContainText('Join 88 of 90 · 3 clusters left');

    await playground.getByRole('button', { name: 'Reset', exact: true }).click();
    await playground.getByRole('button', { name: 'First', exact: true }).click();
    await playground.getByRole('button', { name: 'Play', exact: true }).click();
    await expect(label).not.toContainText('Join 0 of 89');
    await playground.getByRole('button', { name: 'Reset', exact: true }).click();
    await expect(label).toContainText('Join 87 of 89 · 3 clusters left');
    await page.waitForTimeout(1500); // a playback that was still running would have moved on to 1 cluster by now
    await expect(label).toContainText('Join 87 of 89 · 3 clusters left');
    await expect(playground.getByRole('button', { name: 'Play', exact: true })).toHaveCount(1);
  });

  test('anomaly detection: a file whose columns are exactly related flags no point', async ({ page }) => {
    const playground = await openPlayground(page, `${base}anomaly-detection/`);
    await playground.getByLabel('Data', { exact: true }).selectOption('csv');
    const related = ['celsius,fahrenheit', ...Array.from({ length: 30 }, (_, i) => `${i},${32 + 1.8 * i}`)].join('\n');
    await playground.locator('input[type="file"]').setInputFiles({ name: 'degrees.csv', mimeType: 'text/csv', buffer: Buffer.from(related) });
    await expect(playground.locator('.playground-message')).toContainText('no point can be called strange');
    await expect(playground.locator('.playground-readout')).toContainText('0 of 30 points flagged');
  });
});

test.describe('perceptron lesson', () => {
  const url = '/topics/neural/perceptron/';

  test('the rule can be stepped through point by point; on separable data it ends with a pass without mistakes', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const label = playground.locator('.playback-label');
    const readout = playground.locator('.playground-readout');
    await expect(label).toHaveText('Step 180 of 180 · Finished: pass 3 was made with no mistake. The line separates the two groups.');
    await expect(readout).toContainText(/w₁ = 2\.09/);
    await expect(readout).toContainText(/bias = [−-]11/);
    await expect(playground.locator('.neuron-diagram')).toHaveCount(1);

    await playground.getByRole('button', { name: 'First', exact: true }).click();
    await expect(label).toHaveText('Step 0 of 180 · Start: all the weights are 0. There is no line yet.');
    await expect(readout).toContainText('Weights after this step: w₁ = 0 · w₂ = 0 · bias = 0');
    await playground.getByRole('button', { name: 'Next', exact: true }).click();
    await expect(label).toContainText('Step 1 of 180 · Pass 1, point 1:');
    await expect(readout).toContainText('The right answer is');
  });

  test('data that no line separates never settles, and the page says why; another order and Reset work', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const label = playground.locator('.playback-label');
    await playground.getByLabel('Data', { exact: true }).selectOption('xor');
    await expect(label).toContainText('Stopped after 30 passes.');
    await expect(playground.locator('.playground-message')).toContainText('no straight line separates these two groups');
    await playground.getByRole('button', { name: 'Another order of the points' }).click();
    await expect(playground).not.toContainText('NaN');

    await playground.getByRole('button', { name: 'Reset', exact: true }).click();
    await expect(label).toHaveText('Step 180 of 180 · Finished: pass 3 was made with no mistake. The line separates the two groups.');
    await expect(playground.locator('.playground-message[role="status"]')).toBeHidden();

    await playground.getByRole('button', { name: 'Another order of the points' }).click();
    await expect(label).toContainText('was made with no mistake');
  });
});

test.describe('multi-layer network lesson', () => {
  const url = '/topics/neural/multi-layer-network/';

  test('the finished training is shown; the start, and a network of one neuron, are worse', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const label = playground.locator('.playback-label');
    await expect(label).toContainText(/Training step 1000 · loss = 0\.013\d · right for 100% of the points · Finished after 1000 steps\./);
    await expect(playground.locator('.network-diagram')).toHaveCount(1);
    await expect(playground.locator('.network-diagram circle')).toHaveCount(7); // 2 inputs, 4 hidden neurons, 1 output
    await expect(playground.locator('.network-diagram line')).toHaveCount(12);
    await expect(playground.locator('.network-diagram line title').first()).toHaveText(/^weight [−-]?[0-9.]+$/);

    await playground.getByRole('button', { name: 'First', exact: true }).click();
    await expect(label).toContainText('Training step 0 · loss = 0.681 · right for 43% of the points · Start: the weights are small random numbers.');

    await playground.locator('#neurons-slider-input').fill('1');
    await expect(label).toContainText(/right for 8[78]% of the points/);
    await expect(playground.locator('.network-diagram circle')).toHaveCount(4);
    await playground.locator('#layers-slider-input').fill('2');
    await playground.locator('#neurons-slider-input').fill('8');
    await expect(playground.locator('.network-diagram circle')).toHaveCount(19);
    await expect(label).toContainText('right for 100% of the points');
    await expect(playground).not.toContainText('NaN');
  });

  test('without an activation function the page says that the border is one straight line; Reset restores the start', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const label = playground.locator('.playback-label');
    await playground.getByLabel('Activation function of the hidden neurons').selectOption('identity');
    await expect(playground.locator('.playground-message')).toContainText('The border is one straight line, however many neurons there are.');
    await expect(label).toContainText('right for 88% of the points');

    await playground.getByLabel('Activation function of the hidden neurons').selectOption('relu');
    await expect(playground.locator('.playground-readout')).toContainText('ReLU neurons that give 0 for every point (they cannot learn any more): 0 of 4');
    await playground.getByRole('button', { name: 'New random start' }).click();
    await expect(playground).not.toContainText('NaN');

    await playground.getByRole('button', { name: 'Reset', exact: true }).click();
    await expect(label).toContainText(/Training step 1000 · loss = 0\.013\d · right for 100%/);
    await expect(playground.locator('.playground-message[role="status"]')).toBeHidden();
  });

  test('the table of the activation functions follows the slider', async ({ page }) => {
    const playground = await openNthPlayground(page, url, 1);
    const row = (name: string) => playground.locator('tbody tr').filter({ hasText: name });
    await expect(row('Sigmoid')).toContainText('0.731');
    await expect(row('Sigmoid')).toContainText('0.197');
    await playground.locator('#activation-input-slider-input').fill('6');
    await expect(row('Sigmoid')).toContainText('0.00247');
    await expect(row('ReLU').locator('td')).toHaveText(['6', '1']);
    await expect(row('Step').locator('td')).toHaveText(['1', '0']);
    await playground.locator('#activation-input-slider-input').fill('-3');
    await expect(row('ReLU').locator('td')).toHaveText(['0', '0']);
    await playground.getByRole('button', { name: 'Reset', exact: true }).click();
    await expect(row('Tanh')).toContainText('0.762');
  });
});

test.describe('backpropagation lesson', () => {
  const url = '/topics/neural/backpropagation/';

  test('the four stages of one training step show the numbers of the worked example', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const label = playground.locator('.playback-label');
    const calc = playground.locator('.playground-readout').first();
    const diagram = playground.locator('.backprop-diagram');
    const row = (name: string) => playground.locator('tbody tr').filter({ has: page.getByRole('rowheader', { name, exact: true }) });

    await expect(label).toContainText('1. Forward pass');
    await expect(calc).toContainText('Hidden neuron 1: z = 1 × 2 + (-1) × 1 + 0 = 1, and ReLU gives 1');
    await expect(diagram).toContainText('chance = 0.622');
    await expect(diagram).not.toContainText('δ');
    await expect(row('w₁₁').locator('td')).toHaveText(['weight from x₁ to hidden neuron 1', '1', '—', '—']);

    await playground.getByRole('button', { name: 'Next', exact: true }).click();
    await expect(label).toContainText('2. Loss');
    await expect(calc).toContainText('Loss = −ln(0.622) = 0.474');

    await playground.getByRole('button', { name: 'Next', exact: true }).click();
    await expect(label).toContainText('3. Backward pass');
    await expect(diagram).toContainText('δ = -0.378');
    await expect(diagram).toContainText('δ = 0.755');
    await expect(row('w₂₁').locator('td')).toHaveText(['weight from x₁ to hidden neuron 2', '0.5', '1.51', '—']);

    await playground.getByRole('button', { name: 'Next', exact: true }).click();
    await expect(label).toContainText('4. Update');
    await expect(row('w₁₁').locator('td')).toHaveText(['weight from x₁ to hidden neuron 1', '1', '-0.755', '1.08']);
    await expect(calc).toContainText('With the new numbers the loss is 0.165. Before it was 0.474.');

    await playground.getByRole('button', { name: 'Take this step' }).click();
    await expect(label).toContainText('1. Forward pass');
    await expect(diagram).toContainText('chance = 0.848');
    await expect(playground).toContainText('Steps taken: 1');
    await expect(playground.getByRole('heading', { name: 'The loss after every step that you took' })).toBeVisible();
  });

  test('the check by nudging agrees with the gradient, and says why not at the kink of ReLU; Reset restores the example', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const check = playground.locator('.playground-readout').nth(1);
    await expect(check).toContainText('Slope by nudging = difference ÷ 0.0002 = -0.755');
    await expect(check).toContainText('Gradient from the backward pass = -0.755 · The two agree.');
    await playground.getByLabel('Number to nudge').selectOption('7');
    await expect(check).toContainText('Gradient from the backward pass = -0.189 · The two agree.');

    await playground.getByLabel('Number to nudge').selectOption('0');
    await playground.locator('#backprop-param-1-slider-input').fill('-2');
    await expect(check).toContainText('The two do not agree.');
    await expect(playground).toContainText('the kink of ReLU');
    await expect(playground).toContainText('Hidden neuron 1 gives 0');
    await expect(playground).not.toContainText('NaN');

    await playground.getByLabel('Activation function of the hidden neurons').selectOption('sigmoid');
    await expect(check).toContainText('The two agree.');
    await playground.getByLabel('Right answer').selectOption('0');
    await playground.getByRole('button', { name: 'Last', exact: true }).click();
    await expect(playground).not.toContainText('NaN');

    await playground.getByRole('button', { name: 'Reset', exact: true }).click();
    await expect(playground.locator('.playback-label')).toContainText('1. Forward pass');
    await expect(playground.locator('.backprop-diagram')).toContainText('chance = 0.622');
  });
});

test.describe('training tricks lesson', () => {
  const url = '/topics/neural/training-tricks/';

  test('without a trick the network overfits; early stopping and weight decay change that', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const label = playground.locator('.playback-label');
    const readout = playground.locator('.playground-readout');
    await expect(label).toHaveText('Training step 1500 · Finished after 1500 steps.');
    await expect(readout).toContainText(/Training loss: 0\.0[12]\d* \(right for 99%\) · validation loss: 0\.4\d+ \(right for 9[234]%\)/);
    await expect(readout).toContainText(/Lowest validation loss of this run: 0\.17\d at step 105/);
    await expect(readout).toContainText('The network that is kept: step 1500');

    await playground.getByLabel('Early stopping', { exact: true }).check();
    await expect(label).toContainText(/Stopped early at step 255: the validation loss was last better at step 105\./);
    await expect(readout).toContainText('The network that is kept: step 105');
    await expect(playground.locator('#patience-slider-input')).toBeEnabled();

    await playground.getByLabel('Early stopping', { exact: true }).uncheck();
    await expect(playground.locator('#patience-slider-input')).toBeDisabled();
    await playground.locator('#decay-slider-input').fill('0.005');
    await expect(readout).toContainText(/Size of the weights: 5\.\d/);
    // the weight decay run is chaotic enough that engines differ in the second digit (Node gives 0.21, Chromium 0.18)
    await expect(readout).toContainText(/Training loss: 0\.1\d+ .* validation loss: 0\.(1[5-9]|2[0-4])\d* /);
    await expect(playground).not.toContainText('NaN');
  });

  test('starting weights of 0 never learn, and the page says why; dropout, single points and Reset work', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const readout = playground.locator('.playground-readout');
    await playground.locator('#start-size-slider-input').fill('0');
    await expect(playground.locator('.playground-message')).toContainText('All the weights start at 0.');
    await expect(readout).toContainText('Training loss: 0.693');

    await playground.locator('#start-size-slider-input').fill('1');
    await playground.locator('#dropout-slider-input').fill('0.2');
    await expect(readout).toContainText(/Training loss: 0\.2\d+ /);
    await playground.getByLabel('Points in each step (mini-batch)').selectOption('1');
    await expect(playground).not.toContainText('NaN');
    await expect(playground).not.toContainText('Infinity');

    await playground.getByRole('button', { name: 'Reset', exact: true }).click();
    await expect(playground.locator('.playback-label')).toHaveText('Training step 1500 · Finished after 1500 steps.');
    await expect(playground.locator('.playground-message[role="status"]')).toBeHidden();
  });

  test('the gradient in every layer: healthy, fading with the sigmoid, huge with big ReLU weights', async ({ page }) => {
    const playground = await openNthPlayground(page, url, 1);
    const readout = playground.locator('.playground-readout');
    await expect(readout).toContainText('The gradients have a healthy size in every layer.');
    await playground.getByLabel('Activation function').selectOption('sigmoid');
    await playground.locator('#deep-size-slider-input').fill('1');
    await expect(readout).toContainText('The gradient fades on the way back');
    await expect(readout).toContainText('Layer 1: 0.00000024');
    await playground.getByLabel('Activation function').selectOption('relu');
    await playground.locator('#deep-size-slider-input').fill('3');
    await expect(readout).toContainText('The gradients are huge.');
    await playground.locator('#deep-size-slider-input').fill('0.1');
    await expect(readout).toContainText('almost 0 in every layer');
    await expect(readout).not.toContainText(/\de-\d/);
    await playground.getByRole('button', { name: 'Reset', exact: true }).click();
    await expect(readout).toContainText('healthy size');
  });
});

test.describe('Which algorithm when? (chooser) and the comparison pages', () => {
  const url = '/topics/wrap-up/which-algorithm-when/';
  const NUMBER_OR_GROUP = 'Is the answer a number or a group?';

  test('the chooser starts with three lessons, hides questions that do not apply, and Reset brings back the start', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const suggestions = playground.locator('.chooser-suggestions li');
    await expect(suggestions).toHaveCount(3);
    await expect(suggestions.first()).toContainText('Linear regression');
    await expect(playground.getByRole('group', { name: NUMBER_OR_GROUP })).toBeVisible();

    await playground.getByLabel('No, I only have the examples').check();
    await expect(playground.getByRole('group', { name: NUMBER_OR_GROUP })).toHaveCount(0);
    await playground.getByLabel('Examples that are unusual').check();
    await expect(suggestions).toHaveCount(2);
    await expect(suggestions.first().getByRole('link')).toHaveAttribute('href', '/topics/unsupervised/anomaly-detection/');

    await playground.getByLabel('Pictures, sound or text').check();
    await expect(playground.locator('fieldset')).toHaveCount(2);
    await expect(suggestions.first()).toContainText('Principal component analysis');

    await playground.getByRole('button', { name: 'Reset', exact: true }).click();
    await expect(playground.getByLabel('Yes, every example has its answer')).toBeChecked();
    await expect(suggestions).toHaveCount(3);
    await expect(suggestions.first()).toContainText('Linear regression');
  });

  test('the chooser can be used with the keyboard alone', async ({ page }) => {
    const playground = await openPlayground(page, url);
    await playground.getByLabel('Yes, every example has its answer').focus();
    await page.keyboard.press('ArrowDown');
    await expect(playground.getByLabel('No, I only have the examples')).toBeChecked();
    await expect(playground.getByRole('group', { name: 'What do you want to find?' })).toBeVisible();
    await expect(playground.locator('.chooser-suggestions li').first()).toContainText('K-means clustering');
  });

  test('/compare/ shows every topic of the site map exactly once, and every written lesson links to its page', async ({ page }) => {
    const errors: string[] = [];
    page.on('pageerror', (error) => errors.push(error.message));
    page.on('console', (message) => message.type() === 'error' && errors.push(message.text()));
    await page.goto('/compare/');
    await expect(page.locator('tr[data-slug]')).toHaveCount(allTopics().length);
    for (const { slug } of allTopics()) {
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
    await expect(page.locator('tr[data-slug]')).toHaveCount(allTopics().length);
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

test.describe('One full project lesson', () => {
  const url = '/topics/wrap-up/full-project/';

  test('the threshold changes the confusion matrix, and its four numbers always add up to the 500 test rows', async ({ page }) => {
    const playground = await openPlayground(page, url);
    await playground.getByLabel('Mistakes on the test rows, for a threshold you choose').check();
    const counts = playground.locator('.confusion-table strong');
    const values = playground.locator('.metric-value');
    // the order on the page: true positives, false negatives, false positives, true negatives
    await expect(counts).toHaveText(['55', '73', '22', '350']);
    await expect(values).toHaveText(['0.430', '0.714', '0.810']);

    const slider = playground.locator('#project-threshold-input');
    for (const [threshold, expected] of [
      ['0.3', ['90', '38', '63', '309']],
      ['0', ['128', '0', '372', '0']],
      ['1', ['0', '128', '0', '372']],
    ] as const) {
      await slider.fill(threshold);
      await expect(counts).toHaveText([...expected]);
      const sum = (await counts.allInnerTexts()).reduce((total, text) => total + Number(text), 0);
      expect(sum).toBe(500);
    }
    await expect(values.nth(1)).toHaveText('—');
    await expect(playground).toContainText('precision cannot be worked out');
    await expect(playground).not.toContainText('NaN');
  });

  test('the three views switch, and Reset brings back the start', async ({ page }) => {
    const playground = await openPlayground(page, url);
    await expect(playground.locator('table')).toContainText('gradient boosting');
    await expect(playground.locator('table')).toContainText('0.829');

    await playground.getByLabel('The column that leaks the answer').check();
    await expect(playground).toContainText('With it: 0.978');
    await expect(playground.locator('.plot-legend')).toContainText('days_since_last_payment');

    await playground.getByLabel('Mistakes on the test rows, for a threshold you choose').check();
    await playground.locator('#project-threshold-input').fill('0.3');
    await playground.getByRole('button', { name: 'Reset', exact: true }).click();
    await expect(playground.getByLabel('Cross-validation scores of the three models')).toBeChecked();
    await playground.getByLabel('Mistakes on the test rows, for a threshold you choose').check();
    await expect(playground.locator('.confusion-table strong')).toHaveText(['55', '73', '22', '350']);
  });

  test('the download link points to the table, which the site serves', async ({ page, request }) => {
    await page.goto(url);
    const link = page.getByRole('link', { name: 'customers.csv' });
    await expect(link).toHaveAttribute('href', '/downloads/customers.csv');
    const response = await request.get('/downloads/customers.csv');
    expect(response.ok()).toBe(true);
    const lines = (await response.text()).trim().split('\n');
    expect(lines[0]).toBe('customer_id,age,months_as_customer,plan,monthly_fee,contract,payment,region,support_calls,hours_used_last_month,days_since_last_payment,left');
    expect(lines).toHaveLength(2001);
  });
});

test.describe('all lessons are written', () => {
  test('the home page links all 42 lessons and shows no "soon" badge', async ({ page }) => {
    await page.goto('/');
    await expect(page.locator('.section-grid a[href^="/topics/"]')).toHaveCount(42);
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
