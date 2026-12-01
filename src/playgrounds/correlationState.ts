// State and drawing data for the lesson "Describing data", part 2: two lists together (hours studied and exam score),
// with their covariance and correlation and four ready-made shapes.

import { clamp, type Domain } from '../components/plot/geometry';
import type { PlaygroundMessage } from '../components/plot/PlaygroundFrame';
import type { PlotPath } from '../components/plot/Plot2D';
import { correlation, covariance } from '../ml/describe';
import type { Point } from '../ml/linearRegression';
import { average } from '../ml/probability';

export const HOURS_DOMAIN: Domain = [0, 10];
export const SCORE_DOMAIN: Domain = [0, 100];

const withHours = (scores: number[]): Point[] => scores.map((y, i) => ({ x: i + 1, y }));

/** Hours studied and exam score of 5 students: the pair of lists of the lesson and its code. */
export const STUDENTS: Point[] = withHours([50, 70, 80, 70, 80]);

export type ShapeId = 'rising' | 'falling' | 'cloud' | 'curve';
export const SHAPES: Record<ShapeId, { label: string; points: Point[] }> = {
  rising: { label: 'Rising line', points: withHours([30, 36, 45, 50, 58, 62, 72, 76, 86]) },
  falling: { label: 'Falling line', points: withHours([88, 80, 75, 64, 60, 52, 45, 38, 30]) },
  cloud: { label: 'Cloud with no link', points: withHours([55, 30, 70, 45, 62, 38, 52, 68, 35]) },
  // 85 − 3 · (hours − 5)²: a clear pattern, but not a straight line
  curve: { label: 'A curve', points: withHours([37, 58, 73, 82, 85, 82, 73, 58, 37]) },
};

export type State = { points: Point[] };
export type Action = { type: 'reset' } | { type: 'movePoint'; index: number; p: Point } | { type: 'useShape'; shape: ShapeId };

export const INITIAL: State = { points: STUDENTS };

/** Kept inside the axes and to one decimal, so points dragged to the same height get exactly the same value. */
const tidy = (value: number, domain: Domain): number => Math.round(clamp(value, domain) * 10) / 10;

export function reduce(state: State, action: Action): State {
  switch (action.type) {
    case 'reset':
      return INITIAL;
    case 'useShape':
      return Object.hasOwn(SHAPES, action.shape) ? { points: SHAPES[action.shape].points } : state;
    case 'movePoint': {
      const { index, p } = action;
      if (!Number.isFinite(p.x) || !Number.isFinite(p.y) || !(index in state.points)) return state;
      const moved = { x: tidy(p.x, HOURS_DOMAIN), y: tidy(p.y, SCORE_DOMAIN) };
      return { points: state.points.map((q, i) => (i === index ? moved : q)) };
    }
  }
}

export type View = {
  /** the students as points (a later point style, a ring or a colour, belongs here) */
  points: Point[];
  covariance: number | null;
  correlation: number | null;
  /** a vertical line at the mean of the hours and a level line at the mean of the scores */
  paths: PlotPath[];
  message: PlaygroundMessage | null;
};

export function view(state: State): View {
  const xs = state.points.map((p) => p.x);
  const ys = state.points.map((p) => p.y);
  const meanX = average(xs)!;
  const meanY = average(ys)!;
  const r = correlation(xs, ys);
  const sameHours = xs.every((x) => x === xs[0]);
  const flat = sameHours ? 'All points have the same hours' : 'All points have the same score';
  return {
    points: state.points,
    covariance: covariance(xs, ys),
    correlation: r,
    paths: [
      { id: 'mean-x', series: 2, thin: true, label: 'Mean of the hours', points: [{ x: meanX, y: SCORE_DOMAIN[0] }, { x: meanX, y: SCORE_DOMAIN[1] }] },
      { id: 'mean-y', series: 3, thin: true, label: 'Mean of the scores', points: [{ x: HOURS_DOMAIN[0], y: meanY }, { x: HOURS_DOMAIN[1], y: meanY }] },
    ],
    message: r === null ? { tone: 'info', text: `${flat}. That list has no spread, so the correlation is not defined: it would divide by 0.` } : null,
  };
}
