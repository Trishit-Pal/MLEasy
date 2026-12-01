import { expect, test, type Locator, type Page } from '@playwright/test';
import { openPlayground } from './helpers';

// The lessons of the section "Probability and distributions".
const tile = (playground: Locator, name: string) =>
  playground.locator('.metric-tile').filter({ has: playground.page().locator('.metric-name', { hasText: new RegExp(`^${name}$`) }) }).locator('.metric-value');

async function drag(page: Page, point: Locator, to: { x: number; y: number }) {
  const from = (await point.locator('.plot-mark').boundingBox())!;
  await page.mouse.move(from.x + from.width / 2, from.y + from.height / 2);
  await page.mouse.down();
  await page.mouse.move(to.x, to.y, { steps: 4 });
  await page.mouse.up();
}

test.describe('describing data lesson', () => {
  const url = '/topics/probability/describing-data/';

  test('one list: the tiles of the travel times, and the far-away point moves the mean tile and not the median tile', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const readout = playground.locator('.playground-readout');
    await expect(tile(playground, 'Mean x̄')).toHaveText('19');
    await expect(tile(playground, 'Median')).toHaveText('18');
    await expect(tile(playground, 'Range')).toHaveText('19');
    await expect(tile(playground, 'IQR')).toHaveText('7');
    await expect(tile(playground, 'Sample spread s')).toHaveText('6.02');
    await expect(tile(playground, 'Skewness')).toHaveText('0.857');
    await expect(readout).toContainText('9 points · 0 points outside the fences (ringed) · fences at 4.5 and 32.5');

    await playground.getByRole('button', { name: 'Add one far-away point' }).click();
    await expect(tile(playground, 'Mean x̄')).toHaveText('23.1');
    await expect(tile(playground, 'Median')).toHaveText('18');
    await expect(tile(playground, 'Sample spread s')).toHaveText('14.2');
    await expect(tile(playground, 'Range')).toHaveText('48');
    await expect(tile(playground, 'IQR')).toHaveText('9');
    await expect(readout).toContainText('10 points · 1 point outside the fences');
    await expect(playground.locator('.plot-ring')).toHaveCount(1);

    await playground.getByRole('button', { name: 'Remove the last point' }).click();
    await expect(tile(playground, 'Mean x̄')).toHaveText('19');
  });

  test('one list with the keyboard: N picks the next point, and the arrow keys move it', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const point = (index: number) => playground.locator(`.plot-point[data-index="${index}"]`);
    await point(0).focus();
    await expect(point(0)).toHaveAttribute('aria-label', 'Point 1 of 9: minutes to get to school 12.00');
    await page.keyboard.press('n');
    await expect(point(1)).toBeFocused();
    await expect(point(1)).toHaveAttribute('aria-label', 'Point 2 of 9: minutes to get to school 14.00');
    await page.keyboard.press('ArrowRight'); // 1% of the axis: 0.7 minutes
    await expect(point(1)).toHaveAttribute('aria-label', 'Point 2 of 9: minutes to get to school 14.70');
    await expect(point(0)).toHaveAttribute('aria-label', 'Point 1 of 9: minutes to get to school 12.00');
    await expect(tile(playground, 'Mean x̄')).toHaveText('19.1');
  });

  test('all points dragged to one value: the page says "not defined" in words and shows no NaN (Review Focus 3)', async ({ page }) => {
    const playground = await openPlayground(page, url);
    const frame = (await playground.locator('.plot-frame').first().boundingBox())!;
    // far to the right (about 55 minutes), away from every original point, so a drag never picks up a moved point
    const target = { x: frame.x + frame.width * 0.8, y: frame.y + frame.height * 0.4 };
    const points = playground.locator('.plot-point');
    for (let i = 0; i < 9; i++) await drag(page, points.nth(i), target);

    await expect(tile(playground, 'Sample spread s')).toHaveText('0');
    await expect(tile(playground, 'Range')).toHaveText('0');
    await expect(tile(playground, 'Skewness')).toHaveText('not defined');
    await expect(playground.locator('.playground-message')).toContainText('the skewness is not defined');
    await expect(playground.locator('.playground-readout')).toContainText('no point is flagged, because the IQR is 0');
    await expect(playground.locator('.plot-ring')).toHaveCount(0);
    expect(await page.locator('main').innerText()).not.toMatch(/\bNaN\b|\bInfinity\b|\bundefined\b/);
  });

  test('two lists: the students, the four ready-made shapes, and "not defined" when all scores are equal', async ({ page }) => {
    const playground = await openPlayground(page, url, 1);
    await expect(tile(playground, 'Covariance')).toHaveText('15');
    await expect(tile(playground, 'Correlation r')).toHaveText('0.775');

    const shapes: [string, string][] = [
      ['Rising line', '0.998'],
      ['Falling line', '-0.999'],
      ['Cloud with no link', '-0.0283'],
      ['A curve', '0'],
    ];
    for (const [name, r] of shapes) {
      await playground.getByRole('button', { name }).click();
      await expect(tile(playground, 'Correlation r'), name).toHaveText(r);
    }

    await playground.getByRole('button', { name: 'Reset' }).click();
    const frame = (await playground.locator('.plot-frame').first().boundingBox())!;
    const points = playground.locator('.plot-point');
    for (let i = 0; i < 5; i++) {
      const box = (await points.nth(i).locator('.plot-mark').boundingBox())!;
      await drag(page, points.nth(i), { x: box.x + box.width / 2, y: frame.y + frame.height * 0.5 });
    }
    await expect(tile(playground, 'Correlation r')).toHaveText('not defined');
    await expect(tile(playground, 'Covariance')).toHaveText('0');
    await expect(playground.locator('.playground-message')).toContainText('the same score');
    expect(await page.locator('main').innerText()).not.toMatch(/\bNaN\b|\bInfinity\b|\bundefined\b/);
  });
});

test.describe('random variables lesson', () => {
  const url = '/topics/probability/random-variables/';

  test('die playground: fair die, loaded die at both ends, two dice, and throwing 1,000 times', async ({ page }) => {
    const playground = await openPlayground(page, url, 0);
    await expect(tile(playground, 'Expected value E\\[X\\]')).toHaveText('3.5');
    await expect(tile(playground, 'Variance Var\\(X\\)')).toHaveText('2.92');

    await playground.getByRole('button', { name: 'Loaded die' }).click();
    await expect(tile(playground, 'Expected value E\\[X\\]')).toHaveText('3.92');
    await expect(tile(playground, 'Variance Var\\(X\\)')).toHaveText('2.74');

    const slider = playground.locator('#load-slider-input');
    await slider.fill('0');
    await expect(tile(playground, 'Expected value E\\[X\\]')).toHaveText('3.5');
    await expect(playground.locator('.playground-readout')).toContainText('bars add up to 1');

    await slider.fill('1');
    await expect(tile(playground, 'Expected value E\\[X\\]')).toHaveText('4.33');
    await expect(playground.locator('.playground-readout')).toContainText('bars add up to 1');

    await playground.getByRole('button', { name: 'Sum of two fair dice' }).click();
    await expect(tile(playground, 'Expected value E\\[X\\]')).toHaveText('7');
    await expect(tile(playground, 'Variance Var\\(X\\)')).toHaveText('5.83');

    await playground.getByRole('button', { name: 'Throw 1,000 times' }).click();
    const avgText = await tile(playground, 'Average of throws').innerText();
    const avg = Number(avgText);
    expect(Number.isFinite(avg)).toBe(true);
    expect(Math.abs(avg - 7)).toBeLessThan(0.5);
    expect(await page.locator('main').innerText()).not.toMatch(/\bNaN\b|\bInfinity\b|\bundefined\b/);
  });

  test('joint table playground: zero covariance, independent table, empty row and all-zero table show "not defined" with no NaN', async ({ page }) => {
    const playground = await openPlayground(page, url, 1);
    await expect(tile(playground, 'Independence')).toHaveText('not independent');
    await expect(tile(playground, 'Covariance Cov\\(X, Y\\)')).toHaveText('0.15');
    await expect(tile(playground, 'Correlation ρ')).toHaveText('0.429');
    await expect(tile(playground, 'Conditional mean E\\[Y \\| X = 1\\]')).toHaveText('0.8');

    await playground.getByRole('button', { name: 'Zero covariance, not independent' }).click();
    await expect(tile(playground, 'Covariance Cov\\(X, Y\\)')).toHaveText('0');
    await expect(tile(playground, 'Independence')).toHaveText('not independent');

    await playground.getByRole('button', { name: 'Fill independent table with same margins' }).click();
    await expect(tile(playground, 'Independence')).toHaveText('independent');

    // Reset and zero out row X = 1 car (counts 3, 6, 1)
    await playground.getByRole('button', { name: '20 families (start)' }).click();
    for (let i = 0; i < 3; i++) await playground.getByRole('button', { name: 'One fewer family with 1 car and 0 children' }).click();
    for (let i = 0; i < 6; i++) await playground.getByRole('button', { name: 'One fewer family with 1 car and 1 child' }).click();
    await playground.getByRole('button', { name: 'One fewer family with 1 car and 2 children' }).click();

    await expect(tile(playground, 'Conditional mean E\\[Y \\| X = 1\\]')).toHaveText('not defined');
    await expect(tile(playground, 'Correlation ρ')).toHaveText('not defined');
    await expect(playground.locator('.playground-message')).toContainText('not defined');

    // Zero out row X = 2 cars (counts 1, 4, 5)
    await playground.getByRole('button', { name: 'One fewer family with 2 cars and 0 children' }).click();
    for (let i = 0; i < 4; i++) await playground.getByRole('button', { name: 'One fewer family with 2 cars and 1 child' }).click();
    for (let i = 0; i < 5; i++) await playground.getByRole('button', { name: 'One fewer family with 2 cars and 2 children' }).click();

    await expect(tile(playground, 'Independence')).toHaveText('not defined');
    await expect(tile(playground, 'Covariance Cov\\(X, Y\\)')).toHaveText('not defined');
    await expect(playground.locator('.playground-message')).toContainText('All cells are 0');
    expect(await page.locator('main').innerText()).not.toMatch(/\bNaN\b|\bInfinity\b|\bundefined\b/);
  });
});

test.describe('discrete distributions lesson', () => {
  const url = '/topics/probability/discrete-distributions/';

  test('all four distributions, slider ends (Review Focus 4), and Poisson comparison overlay work with no NaN', async ({ page }) => {
    const playground = await openPlayground(page, url);
    await expect(tile(playground, 'Mean')).toHaveText('3');
    await expect(tile(playground, 'Variance')).toHaveText('2.1');
    await expect(tile(playground, 'Chance of at most k')).toHaveText('0.65');

    // Binomial slider ends: n = 1..100, p = 0..1
    await playground.locator('#n-slider-input').fill('100');
    await playground.locator('#p-slider-input').fill('0.03');
    await playground.getByLabel(/Show the Poisson/).check();
    await expect(tile(playground, 'Mean')).toHaveText('3');
    await expect(tile(playground, 'Biggest gap to the Poisson')).toBeVisible();

    for (const p of ['0', '1']) {
      await playground.locator('#p-slider-input').fill(p);
      await expect(playground.locator('.playground-readout')).toContainText('adds up to 1');
    }
    await playground.locator('#n-slider-input').fill('1');
    await playground.locator('#p-slider-input').fill('0.5');
    await expect(tile(playground, 'Mean')).toHaveText('0.5');

    // Bernoulli at ends
    await playground.getByRole('button', { name: 'Bernoulli' }).click();
    await playground.locator('#p-slider-input').fill('0');
    await expect(tile(playground, 'Variance')).toHaveText('0');
    await playground.locator('#p-slider-input').fill('1');
    await expect(tile(playground, 'Mean')).toHaveText('1');

    // Geometric at ends (p = 0.01..1)
    await playground.getByRole('button', { name: 'Geometric' }).click();
    await playground.locator('#p-slider-input').fill('0.01');
    await expect(tile(playground, 'Mean')).toHaveText('100');
    await playground.locator('#p-slider-input').fill('1');
    await expect(tile(playground, 'Mean')).toHaveText('1');

    // Poisson at ends (rate = 0.1..30)
    await playground.getByRole('button', { name: 'Poisson' }).click();
    await playground.locator('#rate-slider-input').fill('0.1');
    await expect(tile(playground, 'Mean')).toHaveText('0.1');
    await playground.locator('#rate-slider-input').fill('30');
    await expect(tile(playground, 'Mean')).toHaveText('30');
    await playground.locator('#k-slider-input').fill('30');
    await expect(playground.locator('.playground-readout')).toContainText('adds up to 1');
    expect(await page.locator('main').innerText()).not.toMatch(/\bNaN\b|\bInfinity\b|\bundefined\b/);
  });
});

test.describe('continuous distributions lesson', () => {
  const url = '/topics/probability/continuous-distributions/';

  test('all four curves, slider extremes (Review Focus 4), and sample bars stay finite with no NaN', async ({ page }) => {
    const playground = await openPlayground(page, url);
    await expect(tile(playground, 'Mean')).toHaveText('1');
    await expect(tile(playground, 'Chance in range')).toHaveText('63.2%');

    // Exponential ends: rate 0.2 and 3
    await playground.locator('#rate-slider-input').fill('0.2');
    await expect(tile(playground, 'Mean')).toHaveText('5');
    await playground.locator('#rate-slider-input').fill('3');
    await expect(tile(playground, 'Mean')).toHaveText('0.333');

    // Uniform ends and narrow gap
    await playground.getByRole('button', { name: 'Uniform' }).click();
    await playground.locator('#a-slider-input').fill('-5');
    await playground.locator('#b-slider-input').fill('5');
    await expect(tile(playground, 'Mean')).toHaveText('0');
    await playground.locator('#a-slider-input').fill('2');
    await playground.locator('#b-slider-input').fill('2.1');
    await expect(tile(playground, 'Mean')).toHaveText('2.05');

    // Gamma at shape 1 and 10 (rate stays 3 from exponential above, so shape 1 gives mean 1/3 = 0.333)
    await playground.getByRole('button', { name: 'Gamma' }).click();
    await playground.locator('#shape-slider-input').fill('1');
    await expect(tile(playground, 'Mean')).toHaveText('0.333');
    await playground.locator('#shape-slider-input').fill('10');
    await playground.locator('#rate-slider-input').fill('0.2');
    await expect(tile(playground, 'Mean')).toHaveText('50');
    await playground.locator('#rate-slider-input').fill('3');
    await expect(tile(playground, 'Mean')).toHaveText('3.33');

    // Beta at 1 and 20 + random samples
    await playground.getByRole('button', { name: 'Beta' }).click();
    await playground.locator('#beta-a-slider-input').fill('1');
    await playground.locator('#beta-b-slider-input').fill('20');
    await playground.locator('#samples-slider-input').fill('1000');
    await expect(playground.locator('.playground-readout')).toContainText('of 1000 random values');
    await playground.locator('#beta-a-slider-input').fill('20');
    await expect(tile(playground, 'Mean')).toHaveText('0.5');
    expect(await page.locator('main').innerText()).not.toMatch(/\bNaN\b|\bInfinity\b|\bundefined\b/);
  });
});

test.describe('central limit theorem lesson', () => {
  const url = '/topics/probability/central-limit-theorem/';

  test('pressing Draw 1,000 eight times caps at 5,000 with notice, and Rare yes at n = 1 explains two bars (Review Focus 5)', async ({ page }) => {
    const playground = await openPlayground(page, url);
    await expect(tile(playground, 'Averages kept')).toHaveText('200 / 5000');

    const draw1000 = playground.getByRole('button', { name: 'Draw 1,000' });
    for (let i = 0; i < 8; i++) await draw1000.click();
    await expect(tile(playground, 'Averages kept')).toHaveText('5000 / 5000');
    await expect(playground.locator('.playground-message')).toContainText('5,000 averages kept (the cap)');

    // Rare yes (10%) at sample size 1 -> two bars and explanation notice
    await playground.getByRole('button', { name: 'Rare yes (10%)' }).click();
    await playground.locator('#sample-size-slider-input').fill('1');
    await playground.getByRole('button', { name: 'Draw 100' }).click();
    await expect(playground.locator('.playground-message')).toContainText('0 or 1');
    await expect(tile(playground, 'Averages kept')).toHaveText('100 / 5000');

    // Sample size 100 stays finite
    await playground.locator('#sample-size-slider-input').fill('100');
    await playground.getByRole('button', { name: 'Draw 100' }).click();
    expect(await page.locator('main').innerText()).not.toMatch(/\bNaN\b|\bInfinity\b|\bundefined\b/);
  });
});
