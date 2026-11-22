// Takes the still pictures that are shown instead of a 3D graph on devices that cannot draw 3D.
// Usage:  npm run build && npm run preview   (in one terminal)
//         node scripts/capture-fallbacks.mjs (in another)
// Pictures are saved in public/fallback/. Run it again after changing a 3D graph.
import { chromium } from '@playwright/test';
import { mkdirSync } from 'node:fs';

const BASE = process.env.SITE_URL ?? 'http://localhost:4321';
const OUT = 'public/fallback';
const DRAW_WAIT_MS = 1500;

/** `surface` picks an option in the playground's first dropdown before the picture is taken. */
const SHOTS = [
  { url: '/topics/regression/linear-regression/', out: 'linear-regression-loss.png' },
  { url: '/topics/optimization/gradient-descent/', surface: 'bowl', out: 'surface-bowl.png' },
  { url: '/topics/optimization/gradient-descent/', surface: 'valley', out: 'surface-valley.png' },
  { url: '/topics/optimization/gradient-descent/', surface: 'bumpy', out: 'surface-bumpy.png' },
  { url: '/topics/optimization/momentum/', surface: 'ravine', out: 'surface-ravine.png' },
  { url: '/topics/optimization/stochastic-gradient-descent/', out: 'surface-sgd.png' },
  { url: '/topics/regression/polynomial-regression/', playground: 1, out: 'polynomial-plane.png' }, // the second playground on the page
  { url: '/topics/classification/logistic-regression/', playground: 1, out: 'logistic-surface.png' },
  { url: '/topics/classification/naive-bayes/', out: 'naive-bayes-hills.png' },
  { url: '/topics/classification/support-vector-machines/', playground: 1, out: 'svm-lift.png' },
  { url: '/topics/trees/decision-tree/', playground: 2, out: 'tree-stairs.png' },
  { url: '/topics/trees/gradient-boosting/', playground: 1, out: 'boosting-surface.png' },
  { url: '/topics/neural/multi-layer-network/', out: 'network-surface.png' },
  { url: '/topics/unsupervised/gaussian-mixtures/', out: 'mixture-hills.png' },
  { url: '/topics/unsupervised/pca/', playground: 1, out: 'pca-sheet.png' },
];

mkdirSync(OUT, { recursive: true });
const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1280, height: 900 }, colorScheme: 'light' });
let failed = 0;

for (const shot of SHOTS) {
  try {
    const response = await page.goto(BASE + shot.url);
    if (!response || !response.ok()) {
      console.log(`skipped ${shot.out}: ${shot.url} is not built yet`);
      continue;
    }
    const playground = page.locator('.playground').nth(shot.playground ?? 0);
    await playground.scrollIntoViewIfNeeded();
    await playground.locator('xpath=ancestor::astro-island[not(@ssr)]').waitFor();
    if (shot.surface) await playground.locator('select').first().selectOption(shot.surface);

    const graph = playground.locator('.surface3d-plot').first();
    await graph.evaluate((element) => element.scrollIntoView({ block: 'center', behavior: 'instant' }));
    await graph.locator('canvas').first().waitFor({ timeout: 20_000 });
    await page.waitForTimeout(DRAW_WAIT_MS);
    await graph.screenshot({ path: `${OUT}/${shot.out}` });
    console.log(`saved ${OUT}/${shot.out}`);
  } catch (error) {
    failed++;
    console.error(`FAILED ${shot.out}: ${error.message.split('\n')[0]}`);
  }
}

await browser.close();
process.exit(failed ? 1 : 0);
