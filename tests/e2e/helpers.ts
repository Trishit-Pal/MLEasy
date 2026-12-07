import type { Locator, Page } from '@playwright/test';

// One entry per lesson.
export const LESSONS = [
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
  '/topics/probability/describing-data/',
  '/topics/probability/random-variables/',
  '/topics/probability/discrete-distributions/',
  '/topics/probability/continuous-distributions/',
  '/topics/probability/central-limit-theorem/',
  '/topics/probability/markov-chains-monte-carlo/',
  '/topics/inference/maximum-likelihood/',
  '/topics/inference/confidence-intervals/',
  '/topics/inference/hypothesis-tests/',
  '/topics/inference/choosing-a-test/',
  '/topics/inference/regression-table/',
  '/topics/inference/bootstrap-permutation/',
  '/topics/inference/bayesian-inference/',
  '/topics/experiments/ab-testing/',
  '/topics/experiments/ab-testing-pitfalls/',
  '/topics/experiments/roc-auc-calibration/',
  '/topics/advanced/information-theory/',
  '/topics/advanced/time-series-foundations/',
  '/topics/advanced/variational-multivariate/',
];

/**
 * Opens a lesson and returns one of its playgrounds (0 is the first) once its scripts have loaded,
 * with its 2D graph in the middle of the screen. A playground without a graph at the start (backpropagation)
 * is left where it is.
 */
export async function openPlayground(page: Page, url: string, index = 0): Promise<Locator> {
  await page.goto(url);
  const playground = page.locator('.playground').nth(index);
  await playground.scrollIntoViewIfNeeded();
  await playground.locator('xpath=ancestor::astro-island[not(@ssr)]').waitFor();
  const graph = playground.locator('.plot2d-box').first();
  if ((await graph.count()) > 0) await graph.evaluate((el) => el.scrollIntoView({ block: 'center', behavior: 'instant' }));
  return playground;
}

/**
 * Clicks inside the first graph of a playground, at a share of its width and height.
 * The page scrolls smoothly (for example after a slider below the graph was filled in), so the place of the graph
 * is measured only when it has stopped moving, right before the click.
 */
export async function clickInGraph(page: Page, playground: Locator, shareX: number, shareY: number): Promise<void> {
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
