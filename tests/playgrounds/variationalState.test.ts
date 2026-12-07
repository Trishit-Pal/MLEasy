import { describe, expect, test } from 'vitest';
import { activeViPreset, INITIAL, reduce, view } from '../../src/playgrounds/variationalState';

describe('the variational inference playground state', () => {
  test('ELBO never exceeds log Z and presets highlight mode-seeking vs mass-covering behavior', () => {
    const start = view(INITIAL);
    expect(start.metrics.elbo).toBeLessThanOrEqual(start.metrics.logZ + 1e-12);
    expect(activeViPreset(INITIAL)).toBe('wide');

    const modeState = reduce(INITIAL, { type: 'setPreset', preset: 'mode' });
    const massState = reduce(INITIAL, { type: 'setPreset', preset: 'mass' });
    expect(activeViPreset(modeState)).toBe('mode');
    expect(activeViPreset(massState)).toBe('mass');

    const modeShown = view(modeState);
    const massShown = view(massState);
    expect(modeShown.metrics.elbo).toBeGreaterThan(massShown.metrics.elbo);
    expect(massShown.metrics.forwardKl).toBeLessThan(modeShown.metrics.forwardKl);
  });
});
