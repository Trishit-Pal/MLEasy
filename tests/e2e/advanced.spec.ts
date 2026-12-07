import { expect, test } from '@playwright/test';
import { openPlayground } from './helpers';

test.describe('Milestone 12 advanced lessons and Track 2 hardening', () => {
  test('information theory playground handles modes, presets, zero-weight KL "not defined" and 390px/classroom layouts', async ({ page }) => {
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));

    await page.setViewportSize({ width: 390, height: 844 });
    const pg = await openPlayground(page, '/topics/advanced/information-theory/');
    await expect(pg.locator('.playground-readout')).toContainText('KL(P || Q)');

    await pg.getByRole('button', { name: 'MaxEnt uniform' }).click();
    await expect(pg.locator('.playground-readout')).toContainText('2.00 / 2.00 bits');

    // Zeroing one bin in P while Q stays positive makes KL(Q || P) undefined ("not defined")
    const p3 = pg.locator('#info-p-3-input');
    await p3.fill('0');
    await p3.dispatchEvent('change');
    await expect(pg.locator('.playground-readout')).toContainText('not defined');

    await pg.getByRole('button', { name: 'Mutual information vs correlation' }).click();
    await expect(pg.locator('.playground-readout')).toContainText('Mutual Information I(X; Y)');

    const overflow390 = await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth);
    expect(overflow390).toBe(false);
    expect(await page.locator('.katex-error').count()).toBe(0);
    expect(errors).toEqual([]);
  });

  test('time series playground renders dual split plots and classroom mode without overflow', async ({ page }) => {
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));

    await page.setViewportSize({ width: 1024, height: 768 });
    const pg = await openPlayground(page, '/topics/advanced/time-series-foundations/');
    await page.getByRole('button', { name: 'Classroom mode' }).click();
    await expect(pg.locator('.plot2d-box')).toHaveCount(2);

    await pg.getByRole('button', { name: 'Seasonal wave' }).click();
    await expect(pg.locator('.playground-readout')).toContainText('Periodic');

    const overflowClassroom = await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth);
    expect(overflowClassroom).toBe(false);
    expect(await page.locator('.katex-error').count()).toBe(0);
    expect(errors).toEqual([]);
  });

  test('variational inference playground switches presets and tracks ELBO below log Z', async ({ page }) => {
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));

    const pg = await openPlayground(page, '/topics/advanced/variational-multivariate/');
    await pg.getByRole('button', { name: /Mode-seeking/i }).click();
    await expect(pg.locator('.playground-readout')).toContainText('ELBO = 0.365');

    await pg.getByRole('button', { name: /Mass-covering/i }).click();
    await expect(pg.locator('.playground-readout')).toContainText('Forward KL(p‖q) = 0.691');
    expect(await page.locator('.katex-error').count()).toBe(0);
    expect(errors).toEqual([]);
  });

  test('checklist has 0 uncovered "not taught here yet" topics', async ({ page }) => {
    await page.goto('/checklist/');
    const mainText = await page.locator('main').innerText();
    expect(mainText).not.toContain('not taught here yet');
  });

  test('Bayesian presets report aria-pressed and PlaygroundFrame quiets status live region while dragging', async ({ page }) => {
    const bay = await openPlayground(page, '/topics/inference/bayesian-inference/');
    const balancedBtn = bay.getByRole('button', { name: 'Balanced Beta(2, 2)' });
    const flatBtn = bay.getByRole('button', { name: 'Flat Beta(1, 1)' });
    await expect(balancedBtn).toHaveAttribute('aria-pressed', 'true');
    await flatBtn.click();
    await expect(flatBtn).toHaveAttribute('aria-pressed', 'true');
    await expect(balancedBtn).toHaveAttribute('aria-pressed', 'false');

    const pg = await openPlayground(page, '/topics/probability/continuous-distributions/');
    const slider = pg.locator('input[type="range"]').first();
    const msg = pg.locator('.playground-message');
    await expect(msg).toHaveAttribute('aria-live', 'polite');

    const box = (await slider.boundingBox())!;
    await page.mouse.move(box.x + box.width * 0.5, box.y + box.height * 0.5);
    await page.mouse.down();
    await expect(pg).toHaveAttribute('data-dragging', 'true');
    await expect(msg).toHaveAttribute('aria-live', 'off');
    await page.mouse.up();
    await expect(msg).toHaveAttribute('aria-live', 'polite');
  });
});
