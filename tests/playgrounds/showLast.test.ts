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

// These playgrounds used a smaller "show the last step" index (9999, and 999 in the intro).
// Each view clamps the index to its last frame, so the shared, bigger SHOW_LAST shows exactly the same.
const OLD_INDEX = [
  ['AdaBoost', 9999, (i: number) => adaboost.view({ ...adaboost.INITIAL, stepIndex: i })],
  ['gradient boosting', 9999, (i: number) => boosting.view({ ...boosting.INITIAL, stepIndex: i })],
  ['DBSCAN', 9999, (i: number) => dbscan.view({ ...dbscan.INITIAL, stepIndex: i })],
  ['Gaussian mixture', 9999, (i: number) => gmm.view({ ...gmm.INITIAL, stepIndex: i })],
  ['k-means', 9999, (i: number) => kmeans.view({ ...kmeans.INITIAL, stepIndex: i })],
  ['t-SNE', 9999, (i: number) => tsne.view({ ...tsne.INITIAL, stepIndex: i })],
  ['XGBoost', 9999, (i: number) => xgb.view({ ...xgb.INITIAL, stepIndex: i })],
  ['intro (clusters)', 999, (i: number) => intro.view({ ...intro.INITIAL, mode: 'clusters', step: i })],
] as const;

describe('one "show the last step" index for every playback', () => {
  test('SHOW_LAST is 999999', () => {
    expect(SHOW_LAST).toBe(999999);
  });

  test.each(OLD_INDEX)('%s: SHOW_LAST shows the same last frame as the old index %d', (_, oldIndex, show) => {
    expect(show(SHOW_LAST)).toEqual(show(oldIndex));
  });

  test('every playground starts on the last step', () => {
    for (const start of [adaboost.INITIAL, boosting.INITIAL, dbscan.INITIAL, gmm.INITIAL, kmeans.INITIAL, tsne.INITIAL, xgb.INITIAL]) {
      expect(start.stepIndex).toBe(SHOW_LAST);
    }
    expect(intro.INITIAL.step).toBe(SHOW_LAST);
  });
});
