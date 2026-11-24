import { expect, test } from '@playwright/test';
import { openPlayground } from './helpers';

// The lessons of the Neural networks section.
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
    const playground = await openPlayground(page, url, 1);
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
    const playground = await openPlayground(page, url, 1);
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
