// State and drawing data for the "Vectors and matrices" playground.
// Mode "vectors": two arrows that can be dragged. Mode "matrix": a 2 by 2 matrix that moves a shape.

import { clamp, type Domain } from '../components/plot/geometry';
import { add, angleBetween, determinant, dot, length, matVec } from '../ml/linalg';
import type { Vec2 } from '../ml/surfaces';

export const AXIS: Domain = [-5, 5];
/** Dragged arrows snap to one decimal, so the numbers on screen are easy to read and to check by hand. */
const SNAP = 10;
const NEARLY_ZERO = 1e-9;

export type Mode = 'vectors' | 'matrix';
export type PresetId = 'identity' | 'scale' | 'stretch' | 'rotate' | 'shear' | 'flip' | 'squash';
export const PRESETS: Record<PresetId, { label: string; matrix: number[][] }> = {
  identity: { label: 'Do nothing (identity)', matrix: [[1, 0], [0, 1]] },
  scale: { label: 'Make it twice as big', matrix: [[2, 0], [0, 2]] },
  stretch: { label: 'Stretch sideways', matrix: [[2, 0], [0, 1]] },
  rotate: { label: 'Quarter turn', matrix: [[0, -1], [1, 0]] },
  shear: { label: 'Lean to the right (shear)', matrix: [[1, 1], [0, 1]] },
  flip: { label: 'Mirror left to right', matrix: [[-1, 0], [0, 1]] },
  squash: { label: 'Squash flat onto a line', matrix: [[1, 1], [1, 1]] },
};

/** The outline of a letter F. It is different on every side, so turns and mirrors are easy to see. */
export const SHAPE: Vec2[] = [
  { x: 0, y: 0 },
  { x: 0.5, y: 0 },
  { x: 0.5, y: 0.8 },
  { x: 1.2, y: 0.8 },
  { x: 1.2, y: 1.2 },
  { x: 0.5, y: 1.2 },
  { x: 0.5, y: 1.6 },
  { x: 1.5, y: 1.6 },
  { x: 1.5, y: 2 },
  { x: 0, y: 2 },
  { x: 0, y: 0 },
];

export type State = { mode: Mode; a: Vec2; b: Vec2; matrix: number[][] };
export type Action =
  | { type: 'reset' }
  | { type: 'setMode'; mode: Mode }
  | { type: 'moveA'; p: Vec2 }
  | { type: 'moveB'; p: Vec2 }
  | { type: 'setPreset'; preset: PresetId }
  | { type: 'setCell'; row: number; column: number; value: number };

export const INITIAL: State = { mode: 'vectors', a: { x: 3, y: 1 }, b: { x: 1, y: 2.5 }, matrix: PRESETS.shear.matrix };

function snapped(p: Vec2): Vec2 {
  const tidy = (value: number) => clamp(Math.round(value * SNAP) / SNAP, AXIS);
  return { x: tidy(p.x), y: tidy(p.y) };
}

export function reduce(state: State, action: Action): State {
  switch (action.type) {
    case 'reset':
      return INITIAL;
    case 'setMode':
      return { ...state, mode: action.mode };
    case 'moveA':
      return { ...state, a: snapped(action.p) };
    case 'moveB':
      return { ...state, b: snapped(action.p) };
    case 'setPreset':
      return { ...state, matrix: PRESETS[action.preset].matrix };
    case 'setCell':
      return {
        ...state,
        matrix: state.matrix.map((row, r) => row.map((value, c) => (r === action.row && c === action.column ? action.value : value))),
      };
  }
}

export type View = {
  // ---- vectors ----
  sum: Vec2;
  lengthA: number;
  lengthB: number;
  dot: number;
  /** degrees between the two arrows; null when one of them has length 0 */
  angle: number | null;
  /** what the sign of the dot product says about the two directions */
  facing: 'same' | 'right-angle' | 'opposite';
  // ---- matrix ----
  /** the shape after the matrix has moved every one of its points */
  transformed: Vec2[];
  /** where the arrow (1, 0) lands: the first column of the matrix */
  firstColumn: Vec2;
  /** where the arrow (0, 1) lands: the second column of the matrix */
  secondColumn: Vec2;
  determinant: number;
  /** true when the matrix squashes the whole shape onto a line or a point */
  isFlat: boolean;
};

export function view(state: State): View {
  const product = dot(state.a, state.b);
  const det = determinant(state.matrix);
  const move = (p: Vec2): Vec2 => {
    const [x, y] = matVec(state.matrix, [p.x, p.y]);
    return { x, y };
  };

  return {
    sum: add(state.a, state.b),
    lengthA: length(state.a),
    lengthB: length(state.b),
    dot: product,
    angle: angleBetween(state.a, state.b),
    facing: product > NEARLY_ZERO ? 'same' : product < -NEARLY_ZERO ? 'opposite' : 'right-angle',
    transformed: SHAPE.map(move),
    firstColumn: move({ x: 1, y: 0 }),
    secondColumn: move({ x: 0, y: 1 }),
    determinant: det,
    isFlat: Math.abs(det) < NEARLY_ZERO,
  };
}
