// State and drawing data for the two playgrounds of the "Slopes, derivatives and gradients" lesson:
// the slope of a curve at a point, and the gradient of a surface at a point.

import { clamp, type Domain } from '../components/plot/geometry';
import type { Line, Point } from '../ml/linearRegression';
import { SURFACES, type SurfaceId, type Vec2 } from '../ml/surfaces';

// ---------- Part 1: the slope of a curve ----------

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

export type SlopeState = { curve: CurveId; x: number; gap: number };
export type SlopeAction =
  | { type: 'reset' }
  | { type: 'setCurve'; curve: CurveId }
  | { type: 'setX'; x: number }
  | { type: 'setGap'; gap: number };

export const SLOPE_INITIAL: SlopeState = { curve: 'square', x: 1, gap: 1 };

export function reduceSlope(state: SlopeState, action: SlopeAction): SlopeState {
  switch (action.type) {
    case 'reset':
      return SLOPE_INITIAL;
    case 'setCurve':
      return { ...state, curve: action.curve };
    case 'setX':
      return { ...state, x: clamp(action.x, X_RANGE) };
    case 'setGap':
      return { ...state, gap: clamp(action.gap, GAP_RANGE) }; // never 0: the slope between a point and itself has no meaning
  }
}

export type SlopeView = {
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

export function slopeView(state: SlopeState): SlopeView {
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

// ---------- Part 2: the gradient of a surface ----------

export const GRADIENT_SURFACES: SurfaceId[] = ['bowl', 'valley'];
export const MAX_TRAIL = 200;
export const STEP_SIZE_RANGE: Domain = [0.01, 0.3];
/** Arrows are drawn this many map units long for each unit of gradient, but never longer than MAX_ARROW. */
const ARROW_SCALE = 0.15;
const MAX_ARROW = 1.5;
const FLAT_GRADIENT = 0.01;

export type GradientState = { surface: SurfaceId; p: Vec2; stepSize: number; trail: Vec2[] };
export type GradientAction =
  | { type: 'reset' }
  | { type: 'setSurface'; surface: SurfaceId }
  | { type: 'move'; p: Vec2 }
  | { type: 'step' }
  | { type: 'setStepSize'; stepSize: number };

export const GRADIENT_INITIAL: GradientState = { surface: 'bowl', p: SURFACES.bowl.start, stepSize: 0.1, trail: [] };

function onMap(surface: SurfaceId, p: Vec2): Vec2 {
  return { x: clamp(p.x, SURFACES[surface].xDomain), y: clamp(p.y, SURFACES[surface].yDomain) };
}

export function reduceGradient(state: GradientState, action: GradientAction): GradientState {
  switch (action.type) {
    case 'reset':
      return GRADIENT_INITIAL;
    case 'setSurface':
      if (!GRADIENT_SURFACES.includes(action.surface)) return state;
      return { ...state, surface: action.surface, p: SURFACES[action.surface].start, trail: [] };
    case 'move':
      return { ...state, p: onMap(state.surface, action.p), trail: [] };
    case 'step': {
      const g = SURFACES[state.surface].grad(state.p);
      const next = onMap(state.surface, { x: state.p.x - state.stepSize * g.x, y: state.p.y - state.stepSize * g.y });
      return { ...state, p: next, trail: [...state.trail, state.p].slice(-MAX_TRAIL) };
    }
    case 'setStepSize':
      return { ...state, stepSize: clamp(action.stepSize, STEP_SIZE_RANGE) };
  }
}

export type Arrow = { from: Vec2; to: Vec2 };
export type GradientView = {
  gradient: Vec2;
  height: number;
  /** points the way the ground rises fastest */
  uphill: Arrow;
  /** the opposite way: where gradient descent steps */
  downhill: Arrow;
  /** true when the ground is flat here, so there is no direction to show */
  isFlat: boolean;
  /** where the point has been, ending at where it is now */
  path: Vec2[];
};

/** The share (0 to 1 or more) of a move `delta` from `from` that fits before the edge of the range is reached. */
function roomAlong(from: number, delta: number, [low, high]: Domain): number {
  if (delta === 0) return Infinity;
  return (delta > 0 ? high - from : from - low) / Math.abs(delta);
}

export function gradientView(state: GradientState): GradientView {
  const surface = SURFACES[state.surface];
  const gradient = surface.grad(state.p);
  const size = Math.hypot(gradient.x, gradient.y);
  const scale = size === 0 ? 0 : Math.min(ARROW_SCALE, MAX_ARROW / size);
  const reach = { x: gradient.x * scale, y: gradient.y * scale };
  // an arrow is made shorter (never turned) when its tip would leave the map
  const tip = (sign: 1 | -1): Vec2 => {
    const fit = Math.min(1, roomAlong(state.p.x, sign * reach.x, surface.xDomain), roomAlong(state.p.y, sign * reach.y, surface.yDomain));
    return { x: state.p.x + sign * reach.x * fit, y: state.p.y + sign * reach.y * fit };
  };

  return {
    gradient,
    height: surface.f(state.p),
    uphill: { from: state.p, to: tip(1) },
    downhill: { from: state.p, to: tip(-1) },
    isFlat: size < FLAT_GRADIENT,
    path: [...state.trail, state.p],
  };
}
