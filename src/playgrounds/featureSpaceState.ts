// Drawing data for the polynomial regression lesson, part 2: the stopping-distance data in 3D, with the speed and the speed
// squared as two inputs.

import braking from '../data/datasets/braking.json';
import { plainCoefficients, polyFit, polyPredict } from '../ml/polynomial';

const SPACE_GRID = 13;
/** The second input is drawn as x² ÷ 100, so that its axis labels are numbers of the same size as on the other two axes (0 to 144, not 0 to 14,400). */
export const SQUARE_UNIT = 100;
const SPACE_MAX_SPEED = 120;

/**
 * The stopping-distance data seen with two inputs instead of one: the speed and the speed squared.
 * In that space the degree 2 model is a flat plane, and the curve of the 2D graph is the line where
 * the plane passes over the path (x, x²). A degree 1 model is a plane too, but one that cannot tilt
 * along the second input.
 */
export function view(degree: 1 | 2 = 2) {
  const model = polyFit(braking, degree)!;
  const [a0, a1, a2 = 0] = plainCoefficients(model);
  const steps = Array.from({ length: SPACE_GRID }, (_, i) => i / (SPACE_GRID - 1));
  const x = steps.map((t) => t * SPACE_MAX_SPEED);
  const y = steps.map((t) => (t * SPACE_MAX_SPEED ** 2) / SQUARE_UNIT);
  const curveX = Array.from({ length: 61 }, (_, i) => (i / 60) * SPACE_MAX_SPEED);
  return {
    x,
    y,
    z: y.map((second) => x.map((first) => a0 + a1 * first + a2 * SQUARE_UNIT * second)),
    points: braking.map((p) => ({ x: p.x, y: p.x ** 2 / SQUARE_UNIT, z: p.y })),
    curve: { x: curveX, y: curveX.map((value) => value ** 2 / SQUARE_UNIT), z: curveX.map((value) => polyPredict(model, value)) },
  };
}
