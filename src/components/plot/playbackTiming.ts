// How fast the Play button moves through the frames of a playback.

const FAST_TICK_MS = 50; // about 20 frames per second, for runs with many steps
const SLOW_TICK_MS = 800; // the longest one frame is held
const SHORT_RUN_MS = 4000; // a run with few steps is spread over about this long, so each step can be watched

/** The step index that means "show the last step". Every view clamps the index to its last frame. */
export const SHOW_LAST = 999999;

/** The step a playback jumps to: rounded and never below 0, or the current step when `i` is not a finite number. */
export function stepIndexOr(i: number, current: number): number {
  return Number.isFinite(i) ? Math.max(0, Math.round(i)) : current;
}

/** The time one frame stays on the screen when a run has `lastIndex` steps to play. */
export function playbackTickMs(lastIndex: number): number {
  if (!Number.isFinite(lastIndex)) return FAST_TICK_MS;
  if (lastIndex <= 0) return SLOW_TICK_MS;
  return Math.round(Math.min(SLOW_TICK_MS, Math.max(FAST_TICK_MS, SHORT_RUN_MS / lastIndex)));
}
