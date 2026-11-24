// State and drawing data for the "Slopes, derivatives and gradients" lesson, part 1: the slope of a curve at a point.
// Part 2 (the gradient of a surface) is in gradientState.ts.

import { clamp, type Domain } from '../components/plot/geometry';
import type { Line, Point } from '../ml/linearRegression';

export type CurveId = 'square' | 'cubic' | 'wave';
export const CURVES: Record<CurveId, { label: string; f(x: number): number; slope(x: number): number }> = {
  square: { label: 'y = x²  (a bowl)', f: (x) => x * x, slope: (x) => 2 * x },
  cubic: { label: 'y = x³ − 3x  (a hill and a valley)', f: (x) => x ** 3 - 3 * x, slope: (x) => 3 * x * x - 3 },
  wave: { label: 'y = 2 sin(x)  (a wave)', f: (x) => 2 * Math.sin(x), slope: (x) => 2 * Math.cos(x) },
};

export const X_RANGE: Domain = [-3, 3];
/** The up-and-down range of the graph for each curve: the whole curve between x = -3 and 3 must fit. */
export const Y_RANGES: Record<CurveId, Domain> = { square: [-10, 10], cubic: [-20, 20], wave: [-10, 10] };
export const GAP_RANGE: Domain = [0.01, 2];
const CURVE_POINTS = 121;
const FLAT_BELOW = 1e-9;

export type State = { curve: CurveId; x: number; gap: number };
export type Action =
  | { type: 'reset' }
  | { type: 'setCurve'; curve: CurveId }
  | { type: 'setX'; x: number }
  | { type: 'setGap'; gap: number };

export const INITIAL: State = { curve: 'square', x: 1, gap: 1 };

export function reduce(state: State, action: Action): State {
  switch (action.type) {
    case 'reset':
      return INITIAL;
    case 'setCurve':
      return { ...state, curve: action.curve };
    case 'setX':
      return { ...state, x: clamp(action.x, X_RANGE) };
    case 'setGap':
      return { ...state, gap: clamp(action.gap, GAP_RANGE) }; // never 0: the slope between a point and itself has no meaning
  }
}

export type View = {
  curve: Point[];
  /** the chosen point on the curve */
  point: Point;
  /** a second point on the curve, `gap` further to the right */
  second: Point;
  /** false when the second point lies outside the graph (it is then not drawn; the line through both points still is) */
  isSecondVisible: boolean;
  yDomain: Domain;
  /** rise over run between the two points */
  secantSlope: number;
  /** the slope of the curve exactly at the chosen point (the derivative) */
  trueSlope: number;
  /** the straight line through both points */
  secantLine: Line;
  /** the straight line that touches the curve at the chosen point */
  tangentLine: Line;
  direction: 'up' | 'down' | 'flat';
};

const lineThrough = (p: Point, slope: number): Line => ({ w: slope, b: p.y - slope * p.x });

export function view(state: State): View {
  const { f, slope } = CURVES[state.curve];
  const point = { x: state.x, y: f(state.x) };
  const second = { x: state.x + state.gap, y: f(state.x + state.gap) };
  const secantSlope = (second.y - point.y) / state.gap;
  const trueSlope = slope(state.x);
  const yDomain = Y_RANGES[state.curve];

  return {
    curve: Array.from({ length: CURVE_POINTS }, (_, i) => {
      const x = X_RANGE[0] + ((X_RANGE[1] - X_RANGE[0]) * i) / (CURVE_POINTS - 1);
      return { x, y: f(x) };
    }),
    point,
    second,
    isSecondVisible: second.x <= X_RANGE[1] && second.y >= yDomain[0] && second.y <= yDomain[1],
    yDomain,
    secantSlope,
    trueSlope,
    secantLine: lineThrough(point, secantSlope),
    tangentLine: lineThrough(point, trueSlope),
    direction: trueSlope > FLAT_BELOW ? 'up' : trueSlope < -FLAT_BELOW ? 'down' : 'flat',
  };
}
