// State and drawing data for the "Slopes, derivatives and gradients" lesson, part 2: the gradient of a surface at a point.

import { clamp, linspace, type Domain } from '../components/plot/geometry';
import type { PlotArrow, PlotHeatmap, PlotPath } from '../components/plot/Plot2D';
import { SURFACES, heightGrid, type SurfaceId, type Vec2 } from '../ml/surfaces';

export const GRADIENT_SURFACES: SurfaceId[] = ['bowl', 'valley'];
export const MAX_TRAIL = 200;
export const STEP_SIZE_RANGE: Domain = [0.01, 0.3];
/** Arrows are drawn this many map units long for each unit of gradient, but never longer than MAX_ARROW. */
const ARROW_SCALE = 0.15;
const MAX_ARROW = 1.5;
const FLAT_GRADIENT = 0.01;
const MAP_COLUMNS = 140;
const MAP_ROWS = 90;
const GRID_3D = 41;

export type State = { surface: SurfaceId; p: Vec2; stepSize: number; trail: Vec2[] };
export type Action =
  | { type: 'reset' }
  | { type: 'setSurface'; surface: SurfaceId }
  | { type: 'move'; p: Vec2 }
  | { type: 'step' }
  | { type: 'setStepSize'; stepSize: number };

export const INITIAL: State = { surface: 'bowl', p: SURFACES.bowl.start, stepSize: 0.1, trail: [] };

function onMap(surface: SurfaceId, p: Vec2): Vec2 {
  return { x: clamp(p.x, SURFACES[surface].xDomain), y: clamp(p.y, SURFACES[surface].yDomain) };
}

export function reduce(state: State, action: Action): State {
  switch (action.type) {
    case 'reset':
      return INITIAL;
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

export type Pictures = { map: PlotHeatmap; grid3d: { x: number[]; y: number[]; z: number[][] } };

/** The map seen from above and the grid of the 3D graph. They depend on the surface only. */
export function computePictures(state: Pick<State, 'surface'>): Pictures {
  const surface = SURFACES[state.surface];
  return {
    map: { values: heightGrid(surface, MAP_COLUMNS, MAP_ROWS), scale: surface.scale },
    grid3d: {
      x: linspace(surface.xDomain[0], surface.xDomain[1], GRID_3D),
      y: linspace(surface.yDomain[0], surface.yDomain[1], GRID_3D),
      z: heightGrid(surface, GRID_3D, GRID_3D),
    },
  };
}

export type Arrow = { from: Vec2; to: Vec2 };
export type View = {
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
  /** the same path on the map, and on the 3D surface */
  trail: PlotPath[];
  path3d: { x: number[]; y: number[]; z: number[]; series: number; name: string }[];
  /** the uphill and downhill arrows; none where the ground is flat */
  arrows: PlotArrow[];
};

/** The share (0 to 1 or more) of a move `delta` from `from` that fits before the edge of the range is reached. */
function roomAlong(from: number, delta: number, [low, high]: Domain): number {
  if (delta === 0) return Infinity;
  return (delta > 0 ? high - from : from - low) / Math.abs(delta);
}

export function view(state: State): View {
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

  const uphill = { from: state.p, to: tip(1) };
  const downhill = { from: state.p, to: tip(-1) };
  const isFlat = size < FLAT_GRADIENT;
  const path = [...state.trail, state.p];

  return {
    gradient,
    height: surface.f(state.p),
    uphill,
    downhill,
    isFlat,
    path,
    trail: [{ id: 'trail', points: path, series: 0, label: 'Where the point has been', thin: true }],
    path3d: [{ x: path.map((p) => p.x), y: path.map((p) => p.y), z: path.map((p) => surface.f(p)), series: 0, name: 'Where the point has been' }],
    arrows: isFlat
      ? []
      : [
          { id: 'uphill', ...uphill, series: 1, label: 'uphill' },
          { id: 'downhill', ...downhill, series: 2, label: 'downhill' },
        ],
  };
}
