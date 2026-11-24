import { describe, expect, test } from 'vitest';
import { SHOW_LAST } from '../../src/components/plot/playbackTiming';
import * as adaboost from '../../src/playgrounds/adaboostState';
import * as boosting from '../../src/playgrounds/boostingState';
import * as dbscan from '../../src/playgrounds/dbscanState';
import * as gmm from '../../src/playgrounds/gmmState';
import * as intro from '../../src/playgrounds/introState';
import * as kmeans from '../../src/playgrounds/kmeansState';
import * as tsne from '../../src/playgrounds/tsneState';
import * as xgb from '../../src/playgrounds/xgbState';

// Each playback view clamps its step index to its last frame, so SHOW_LAST shows the last real step.
const PLAYBACKS = [
  ['AdaBoost', (i: number) => adaboost.view({ ...adaboost.INITIAL, stepIndex: i })],
  ['gradient boosting', (i: number) => boosting.view({ ...boosting.INITIAL, stepIndex: i })],
  ['DBSCAN', (i: number) => dbscan.view({ ...dbscan.INITIAL, stepIndex: i })],
  ['Gaussian mixture', (i: number) => gmm.view({ ...gmm.INITIAL, stepIndex: i })],
  ['k-means', (i: number) => kmeans.view({ ...kmeans.INITIAL, stepIndex: i })],
  ['t-SNE', (i: number) => tsne.view({ ...tsne.INITIAL, stepIndex: i })],
  ['XGBoost', (i: number) => xgb.view({ ...xgb.INITIAL, stepIndex: i })],
  ['intro (clusters)', (i: number) => intro.view({ ...intro.INITIAL, mode: 'clusters', step: i })],
] as const;

describe('one "show the last step" index for every playback', () => {
  test('SHOW_LAST is 999999', () => {
    expect(SHOW_LAST).toBe(999999);
  });

  test.each(PLAYBACKS)('%s: SHOW_LAST shows the same picture as the last real step', (_, show) => {
    const last = show(SHOW_LAST);
    expect(last.lastStep).toBeGreaterThan(0);
    expect(last).toEqual(show(last.lastStep));
  });

  test('every playground starts on the last step', () => {
    for (const start of [adaboost.INITIAL, boosting.INITIAL, dbscan.INITIAL, gmm.INITIAL, kmeans.INITIAL, tsne.INITIAL, xgb.INITIAL]) {
      expect(start.stepIndex).toBe(SHOW_LAST);
    }
    expect(intro.INITIAL.step).toBe(SHOW_LAST);
  });
});
