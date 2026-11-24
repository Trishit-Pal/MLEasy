import { expect, test } from '@playwright/test';
import { clickInGraph, openPlayground } from './helpers';

// The lessons of the Trees and ensembles section.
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
    const playground = await openPlayground(page, url, 1);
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

  test('the tree diagram can be reached with the keyboard, so a wide tree can be scrolled', async ({ page }) => {
    const playground = await openPlayground(page, '/topics/trees/decision-tree/');
    await expect(playground.locator('.tree-diagram').first()).toHaveAttribute('tabindex', '0');
  });

  test('a tree without a question on two equally big groups does not speak of "the biggest group"', async ({ page }) => {
    const playground = await openPlayground(page, '/topics/trees/decision-tree/');
    await playground.locator('#depth-slider-input').fill('0');
    await expect(playground.locator('.playground-message')).toContainText('The biggest groups are equally big');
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
    const playground = await openPlayground(page, url, 1);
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
