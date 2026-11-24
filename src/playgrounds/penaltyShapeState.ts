// State and drawing data for the ridge / lasso / elastic net lesson, part 2: two weights only, to show why lasso reaches
// exactly 0 (the diamond) and ridge does not (the circle).

import { clamp, type Domain } from '../components/plot/geometry';
import type { PlotHeatmap } from '../components/plot/Plot2D';
import type { Point } from '../ml/linearRegression';
import { softThreshold } from '../ml/regularized';

/** The lowest point of the loss, where the two weights would end without a penalty. */
export const SHAPE_BEST: Point = { x: 2, y: 0.6 };
export const SHAPE_ALPHA_RANGE: Domain = [0, 2.5];
export const SHAPE_X_DOMAIN: Domain = [-2.5, 3.5];
export const SHAPE_Y_DOMAIN: Domain = [-2.7, 3.3];
const CIRCLE_POINTS = 73;
const MAP_CELLS = 60;

export type ShapePenalty = 'ridge' | 'lasso';
export type State = { penalty: ShapePenalty; alpha: number };
export type Action = { type: 'reset' } | { type: 'setPenalty'; penalty: ShapePenalty } | { type: 'setAlpha'; alpha: number };

export const INITIAL: State = { penalty: 'lasso', alpha: 0.3 };

export function reduce(state: State, action: Action): State {
  switch (action.type) {
    case 'reset':
      return INITIAL;
    case 'setPenalty':
      return { ...state, penalty: action.penalty };
    case 'setAlpha':
      return { ...state, alpha: Number.isFinite(action.alpha) ? clamp(action.alpha, SHAPE_ALPHA_RANGE) : state.alpha };
  }
}

/** The loss of the small example: half the squared distance to the lowest point. Its level lines are circles. */
export function shapeLoss(w: Point): number {
  return 0.5 * ((w.x - SHAPE_BEST.x) ** 2 + (w.y - SHAPE_BEST.y) ** 2);
}

function circle(centre: Point, radius: number): Point[] {
  return Array.from({ length: CIRCLE_POINTS }, (_, i) => {
    const angle = (2 * Math.PI * i) / (CIRCLE_POINTS - 1);
    return { x: centre.x + radius * Math.cos(angle), y: centre.y + radius * Math.sin(angle) };
  });
}

/** The loss seen from above, for the whole map. It never changes, so it is made once. */
export const SHAPE_MAP: PlotHeatmap = {
  values: Array.from({ length: MAP_CELLS }, (_, row) =>
    Array.from({ length: MAP_CELLS }, (_, column) =>
      shapeLoss({
        x: SHAPE_X_DOMAIN[0] + ((SHAPE_X_DOMAIN[1] - SHAPE_X_DOMAIN[0]) * (column + 0.5)) / MAP_CELLS,
        y: SHAPE_Y_DOMAIN[0] + ((SHAPE_Y_DOMAIN[1] - SHAPE_Y_DOMAIN[0]) * (row + 0.5)) / MAP_CELLS,
      }),
    ),
  ),
};

export type View = {
  /** the two weights that the penalised model ends with */
  solution: Point;
  /** all pairs of weights with the same penalty as the solution: a circle (ridge) or a diamond (lasso), as a closed path */
  region: Point[];
  /** all pairs of weights with the same loss as the solution: a circle around the lowest point */
  lossRing: Point[];
  zeroCount: number;
  loss: number;
};

export function view(state: State): View {
  const { alpha } = state;
  // ridge: loss + (alpha / 2) * (w1² + w2²)   ->  both weights are divided by (1 + alpha)
  // lasso: loss + alpha * (|w1| + |w2|)       ->  alpha is taken off both weights, stopping at 0
  const solution: Point =
    state.penalty === 'ridge'
      ? { x: SHAPE_BEST.x / (1 + alpha), y: SHAPE_BEST.y / (1 + alpha) }
      : { x: softThreshold(SHAPE_BEST.x, alpha), y: softThreshold(SHAPE_BEST.y, alpha) };

  const budget = Math.abs(solution.x) + Math.abs(solution.y);
  const region =
    state.penalty === 'ridge'
      ? circle({ x: 0, y: 0 }, Math.hypot(solution.x, solution.y))
      : [{ x: budget, y: 0 }, { x: 0, y: budget }, { x: -budget, y: 0 }, { x: 0, y: -budget }, { x: budget, y: 0 }];

  return {
    solution,
    region,
    lossRing: circle(SHAPE_BEST, Math.hypot(solution.x - SHAPE_BEST.x, solution.y - SHAPE_BEST.y)),
    zeroCount: [solution.x, solution.y].filter((w) => w === 0).length,
    loss: shapeLoss(solution),
  };
}
