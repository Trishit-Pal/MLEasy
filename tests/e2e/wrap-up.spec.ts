import { expect, test } from '@playwright/test';
import { openPlayground } from './helpers';

// The lessons of the Wrap-up section.
test.describe('Which algorithm when? (chooser)', () => {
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
