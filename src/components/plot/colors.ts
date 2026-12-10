// Colours for graphs that show height as colour (contour maps and coloured regions).

/** How many differently coloured series a graph can show (CSS variables --s0 to --s5). */
export const SERIES_COUNT = 6;

// The "viridis" colour scale: dark purple (low) to yellow (high). It gets steadily brighter,
// so it can be read by colour-blind viewers and on a grey projector.
const VIRIDIS_STOPS: [number, number, number][] = [
  [68, 1, 84],
  [71, 44, 122],
  [59, 81, 139],
  [44, 113, 142],
  [33, 144, 141],
  [39, 173, 129],
  [92, 200, 99],
  [170, 220, 50],
  [253, 231, 37],
];

/** The colour for t between 0 (lowest) and 1 (highest), as [red, green, blue] from 0 to 255. */
export function viridis(t: number): [number, number, number] {
  const clamped = Number.isNaN(t) ? 0 : Math.min(1, Math.max(0, t));
  const position = clamped * (VIRIDIS_STOPS.length - 1);
  const index = Math.min(VIRIDIS_STOPS.length - 2, Math.floor(position));
  const mix = position - index;
  const from = VIRIDIS_STOPS[index] ?? VIRIDIS_STOPS[0]!;
  const to = VIRIDIS_STOPS[index + 1] ?? from;
  return [0, 1, 2].map((c) => Math.round((from[c] ?? 0) + ((to[c] ?? 0) - (from[c] ?? 0)) * mix)) as [number, number, number];
}

// Light-mode series colours (--s0 to --s5 in global.css).
const LIGHT_CLASS_COLORS: [number, number, number][] = [
  [0, 114, 178],
  [213, 94, 0],
  [0, 158, 115],
  [204, 121, 167],
  [176, 124, 0],
  [85, 94, 107],
];

// Dark-mode series colours (--s0 to --s5 under :root[data-theme='dark'] in global.css).
const DARK_CLASS_COLORS: [number, number, number][] = [
  [86, 180, 233],
  [255, 154, 77],
  [62, 214, 168],
  [235, 166, 205],
  [240, 194, 75],
  [200, 206, 216],
];

/** The colour of group number `index` as [red, green, blue]. Numbers past the palette wrap around. */
export function classColor(index: number, dark = false): [number, number, number] {
  const palette = dark ? DARK_CLASS_COLORS : LIGHT_CLASS_COLORS;
  const safe = Number.isInteger(index) && index >= 0 ? index % palette.length : 0;
  return palette[safe] ?? palette[0]!;
}

/**
 * Which of `bands` colour bands a value belongs to (0 = lowest). Drawing in bands
 * makes a colour map read like a contour map. 'log' gives more bands to small values,
 * for surfaces whose heights span a huge range.
 */
export function bandIndex(value: number, min: number, max: number, bands: number, scale: 'linear' | 'log'): number {
  if (!(max > min) || Number.isNaN(value)) return 0;
  const clamped = Math.min(max, Math.max(min, value));
  const t = scale === 'log' ? Math.log1p(clamped - min) / Math.log1p(max - min) : (clamped - min) / (max - min);
  return Math.min(bands - 1, Math.floor(t * bands));
}
