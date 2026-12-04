// State and drawing data for the lesson "Describing data", part 1: one list of numbers on a line,
// with a box plot, the fences of the 1.5 × IQR rule, the mean and the median.

import { plural, short } from '../components/plot/format';
import { clamp, type Domain } from '../components/plot/geometry';
import type { PlaygroundMessage } from '../components/plot/PlaygroundFrame';
import type { PlotPath, PlotPoint } from '../components/plot/Plot2D';
import { fences, median, outliers, quartiles, skewness, spread } from '../ml/describe';
import { average } from '../ml/probability';

/** Minutes to get to school for 9 students: the list of the lesson and its code. */
export const TRAVEL_TIMES = [12, 14, 15, 16, 18, 18, 22, 25, 31];
export const FAR_AWAY = 60;
export const X_DOMAIN: Domain = [0, 70];
export const Y_DOMAIN: Domain = [0, 10];
export const MIN_POINTS = 2;
export const MAX_POINTS = 30;

const POINT_ROW = 4.2; // the height of the points; equal values are stacked above each other
const STACK_STEP = 0.7;
const STACK_TOP = 9.5;
const BOX: Domain = [1.2, 2.8]; // the box plot sits under the points
const CAP = 0.4; // half the height of the little end of a whisker

export type State = { values: number[] };
export type Action =
  | { type: 'reset' }
  | { type: 'addPoint'; x: number }
  | { type: 'movePoint'; index: number; x: number }
  | { type: 'removeLast' }
  | { type: 'addFarAway' };

export const INITIAL: State = { values: TRAVEL_TIMES };

/** Kept inside the axis and to one decimal, so points dragged to the same place get exactly the same value. */
const tidy = (x: number): number => Math.round(clamp(x, X_DOMAIN) * 10) / 10;

function add(state: State, x: number): State {
  if (!Number.isFinite(x) || state.values.length >= MAX_POINTS) return state;
  return { values: [...state.values, tidy(x)] };
}

export function reduce(state: State, action: Action): State {
  switch (action.type) {
    case 'reset':
      return INITIAL;
    case 'addPoint':
      return add(state, action.x);
    case 'addFarAway':
      return add(state, FAR_AWAY);
    case 'movePoint':
      if (!Number.isFinite(action.x) || !(action.index in state.values)) return state;
      return { values: state.values.map((v, i) => (i === action.index ? tidy(action.x) : v)) };
    case 'removeLast':
      return state.values.length > MIN_POINTS ? { values: state.values.slice(0, -1) } : state;
  }
}

export type View = {
  /** the points, equal values stacked, the ones outside the fences ringed */
  points: PlotPoint[];
  /** the box plot, the two fences, the mean and the median */
  paths: PlotPath[];
  mean: number | null;
  median: number | null;
  range: number | null;
  iqr: number | null;
  /** the spread that divides by n − 1 */
  sampleSpread: number | null;
  skewness: number | null;
  fences: { low: number; high: number } | null;
  outlierCount: number;
  /** the line under the graph: how many points, how many are flagged, and where the fences are */
  readout: string;
  message: PlaygroundMessage | null;
};

const upright = (id: string, x: number, series: number, label: string, thin = false): PlotPath => ({
  id,
  series,
  label,
  thin,
  points: [
    { x, y: Y_DOMAIN[0] },
    { x, y: Y_DOMAIN[1] },
  ],
});

function boxPlot(values: number[], q: { q1: number; q2: number; q3: number }, f: { low: number; high: number }): PlotPath[] {
  const [bottom, top] = BOX;
  const middle = (bottom + top) / 2;
  const inside = values.filter((v) => v >= f.low && v <= f.high);
  // the whiskers reach the furthest points that are still inside the fences
  const lowEnd = Math.min(q.q1, ...inside);
  const highEnd = Math.max(q.q3, ...inside);
  const whisker = (id: string, from: number, to: number): PlotPath => ({
    id,
    series: 0,
    label: '',
    points: [
      { x: from, y: middle },
      { x: to, y: middle },
      { x: to, y: middle + CAP },
      { x: to, y: middle - CAP },
    ],
  });
  return [
    {
      id: 'box',
      series: 0,
      label: 'Box plot: the box holds the middle half of the points',
      points: [
        { x: q.q1, y: bottom },
        { x: q.q3, y: bottom },
        { x: q.q3, y: top },
        { x: q.q1, y: top },
        { x: q.q1, y: bottom },
      ],
    },
    { id: 'box-median', series: 0, label: '', points: [{ x: q.q2, y: bottom }, { x: q.q2, y: top }] },
    whisker('whisker-low', q.q1, lowEnd),
    whisker('whisker-high', q.q3, highEnd),
  ];
}

function messageFor(values: number[], iqr: number): PlaygroundMessage | null {
  if (values.every((v) => v === values[0])) {
    return { tone: 'info', text: 'All points sit on one value. The spread is 0, so the skewness is not defined: it would divide by 0. The IQR is 0 too, so no point is flagged.' };
  }
  if (iqr === 0) {
    return {
      tone: 'info',
      text: 'The middle half of the points sit on one value, so the IQR is 0. The 1.5 × IQR rule would then call every point that is not on that value an outlier, so this graph flags none.',
    };
  }
  if (values.length >= MAX_POINTS) return { tone: 'info', text: `This graph takes at most ${MAX_POINTS} points.` };
  return null;
}

function readoutFor(count: number, outlierCount: number, iqr: number, f: { low: number; high: number }): string {
  const fenceText = `fences at ${short(f.low)} and ${short(f.high)}`;
  // with an IQR of 0 a count of 0 would look wrong next to a point that lies plainly beyond the fences
  if (iqr === 0) return `${plural(count, 'point', 'points')} · ${fenceText} (no point is flagged, because the IQR is 0)`;
  return `${plural(count, 'point', 'points')} · ${plural(outlierCount, 'point', 'points')} outside the fences (ringed) · ${fenceText}`;
}

export function view(state: State): View {
  const { values } = state;
  const q = quartiles(values)!; // there are always at least 2 values
  const f = fences(values)!;
  const flagged = new Set(outliers(values));
  const outlierCount = values.filter((v) => flagged.has(v)).length;

  const countsByX = new Map<number, number>();
  for (const x of values) countsByX.set(x, (countsByX.get(x) ?? 0) + 1);
  const seenByX = new Map<number, number>();
  const points: PlotPoint[] = values.map((x) => {
    const below = seenByX.get(x) ?? 0;
    seenByX.set(x, below + 1);
    const totalHere = countsByX.get(x) ?? 1;
    const step = totalHere > 1 ? Math.min(STACK_STEP, (STACK_TOP - POINT_ROW) / (totalHere - 1)) : 0;
    return { x, y: POINT_ROW + below * step, ring: flagged.has(x) };
  });
  const mean = average(values)!;
  const middle = median(values)!;
  const paths: PlotPath[] = [
    ...boxPlot(values, q, f),
    upright('fence-low', f.low, 1, 'Fences: 1.5 × IQR beyond the box', true),
    upright('fence-high', f.high, 1, '', true),
    upright('mean', mean, 2, 'Mean'),
    upright('median', middle, 3, 'Median'),
  ];

  return {
    points,
    paths,
    mean,
    median: middle,
    range: Math.max(...values) - Math.min(...values),
    iqr: q.iqr,
    sampleSpread: spread(values, 'n-1'),
    skewness: skewness(values),
    fences: f,
    outlierCount,
    readout: readoutFor(values.length, outlierCount, q.iqr, f),
    message: messageFor(values, q.iqr),
  };
}
