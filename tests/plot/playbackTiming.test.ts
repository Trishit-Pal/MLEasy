import { describe, expect, test } from 'vitest';
import { playbackTickMs } from '../../src/components/plot/playbackTiming';

describe('how long one playback frame stays on the screen', () => {
  test('a short run is slow enough to watch: k-means with 6 steps takes about 4 seconds, not a third of a second', () => {
    expect(playbackTickMs(6) * 6).toBeGreaterThanOrEqual(3000);
    expect(playbackTickMs(6)).toBeLessThanOrEqual(800);
  });

  test('a single step is shown for most of a second, and never longer', () => {
    expect(playbackTickMs(1)).toBe(800);
    expect(playbackTickMs(0)).toBe(800);
  });

  test('a long run keeps its fast 50 ms frames', () => {
    expect(playbackTickMs(100)).toBe(50);
    expect(playbackTickMs(500)).toBe(50);
  });

  test('a bad value falls back to the fast frame', () => {
    expect(playbackTickMs(NaN)).toBe(50);
  });
});
