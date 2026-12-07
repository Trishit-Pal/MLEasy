import { describe, expect, test } from 'vitest';
import { INITIAL, MAX_LAG, reduce, view } from '../../src/playgrounds/timeSeriesState';

describe('the time series playground state', () => {
  test('AR(1), trend, seasonal and random walk all compute finite ACF bars and MAE metrics', () => {
    for (const kind of ['ar1', 'trend', 'seasonal', 'random-walk'] as const) {
      const s = reduce(INITIAL, { type: 'setKind', kind });
      const shown = view(s);
      expect(shown.acfBars).toHaveLength(MAX_LAG);
      expect(Number.isFinite(shown.naiveMae)).toBe(true);
      expect(Number.isFinite(shown.maMae)).toBe(true);
      expect(Number.isFinite(shown.lag1Acf)).toBe(true);
    }

    const negPhi = view(reduce(INITIAL, { type: 'setPhi', phi: -0.7 }));
    expect(negPhi.lag1Acf).toBeLessThan(0);

    const trend = view(reduce(INITIAL, { type: 'setKind', kind: 'trend' }));
    expect(trend.stationaryLabel).toContain('Non-stationary');
  });
});
