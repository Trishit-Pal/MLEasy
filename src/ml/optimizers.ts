// The optimizers taught on the site, for a problem with two parameters.
// The update rules are the same as PyTorch's, step for step (see scripts/make_fixtures.py).

import { DIVERGE_FACTOR, endedWorse } from './linearRegression';
import type { Vec2 } from './surfaces';

export type OptimizerId = 'gd' | 'momentum' | 'nesterov' | 'adagrad' | 'rmsprop' | 'adam';

export type Hyper = {
  learningRate: number;
  /** how much of the old speed is kept (momentum and Nesterov) */
  momentum: number;
  /** how much of the old squared-gradient average is kept (RMSProp) */
  decay: number;
  /** Adam: how much of the old average gradient is kept */
  beta1: number;
  /** Adam: how much of the old average squared gradient is kept */
  beta2: number;
};

export const DEFAULT_HYPER: Hyper = { learningRate: 0.05, momentum: 0.9, decay: 0.9, beta1: 0.9, beta2: 0.999 };

export const OPTIMIZER_LABELS: Record<OptimizerId, string> = {
  gd: 'Gradient descent',
  momentum: 'Momentum',
  nesterov: 'Nesterov momentum',
  adagrad: 'AdaGrad',
  rmsprop: 'RMSProp',
  adam: 'Adam',
};

const ADAGRAD_EPSILON = 1e-10; // tiny numbers that stop a division by zero
const EPSILON = 1e-8;

export type ScheduleId = 'constant' | 'step' | 'exponential' | 'cosine';

export const SCHEDULE_LABELS: Record<ScheduleId, string> = {
  constant: 'Constant (never changes)',
  step: 'Step decay (halves 3 times)',
  exponential: 'Exponential decay (shrinks smoothly)',
  cosine: 'Cosine (slow, fast, slow)',
};

/** The learning rate to use at `step` (counting from 0) of a run of `totalSteps` steps. */
export function learningRateAt(schedule: ScheduleId, base: number, step: number, totalSteps: number): number {
  const total = Math.max(1, totalSteps);
  switch (schedule) {
    case 'constant':
      return base;
    case 'step':
      // cut in half each time another quarter of the run is finished: 3 times in all, whatever the number of steps
      return base * 0.5 ** Math.min(3, Math.floor((4 * step) / total));
    case 'exponential':
      return base * 0.01 ** (step / total);
    case 'cosine':
      return base * 0.5 * (1 + Math.cos((Math.PI * step) / total));
  }
}

export type OptRun = {
  /** path[0] is the start; then one position per step taken */
  path: Vec2[];
  /** values[i] is the height of the surface at path[i] */
  values: number[];
  /** true when the steps were too big: the run was stopped, or it ended higher than it started */
  diverged: boolean;
};

/**
 * Walks downhill from `start` for `steps` steps with the chosen optimizer.
 * Stops early (diverged = true) when a number is not finite or the value climbs
 * far above where it started. The bad step is never stored.
 */
export function runOptimizer(
  id: OptimizerId,
  grad: (p: Vec2) => Vec2,
  f: (p: Vec2) => number,
  start: Vec2,
  hyper: Hyper,
  steps: number,
  schedule: ScheduleId = 'constant',
): OptRun {
  let p = start;
  let speed = { x: 0, y: 0 }; // momentum's memory of past gradients
  let squares = { x: 0, y: 0 }; // memory of past squared gradients
  let average = { x: 0, y: 0 }; // Adam's average gradient

  const path: Vec2[] = [p];
  const values: number[] = [f(p)];
  const limit = DIVERGE_FACTOR * (values[0] + 1);

  for (let t = 1; t <= steps; t++) {
    const lr = learningRateAt(schedule, hyper.learningRate, t - 1, steps);
    const g = grad(p);
    let move: Vec2; // how far to go, before multiplying by the learning rate

    switch (id) {
      case 'gd':
        move = g;
        break;
      case 'momentum':
        speed = { x: hyper.momentum * speed.x + g.x, y: hyper.momentum * speed.y + g.y };
        move = speed;
        break;
      case 'nesterov':
        speed = { x: hyper.momentum * speed.x + g.x, y: hyper.momentum * speed.y + g.y };
        move = { x: g.x + hyper.momentum * speed.x, y: g.y + hyper.momentum * speed.y };
        break;
      case 'adagrad':
        squares = { x: squares.x + g.x * g.x, y: squares.y + g.y * g.y };
        move = { x: g.x / (Math.sqrt(squares.x) + ADAGRAD_EPSILON), y: g.y / (Math.sqrt(squares.y) + ADAGRAD_EPSILON) };
        break;
      case 'rmsprop':
        squares = {
          x: hyper.decay * squares.x + (1 - hyper.decay) * g.x * g.x,
          y: hyper.decay * squares.y + (1 - hyper.decay) * g.y * g.y,
        };
        move = { x: g.x / (Math.sqrt(squares.x) + EPSILON), y: g.y / (Math.sqrt(squares.y) + EPSILON) };
        break;
      case 'adam': {
        average = { x: hyper.beta1 * average.x + (1 - hyper.beta1) * g.x, y: hyper.beta1 * average.y + (1 - hyper.beta1) * g.y };
        squares = {
          x: hyper.beta2 * squares.x + (1 - hyper.beta2) * g.x * g.x,
          y: hyper.beta2 * squares.y + (1 - hyper.beta2) * g.y * g.y,
        };
        // the averages start at 0, so early on they are too small; dividing fixes that ("bias correction")
        const fixAverage = 1 - hyper.beta1 ** t;
        const fixSquares = 1 - hyper.beta2 ** t;
        move = {
          x: average.x / fixAverage / (Math.sqrt(squares.x / fixSquares) + EPSILON),
          y: average.y / fixAverage / (Math.sqrt(squares.y / fixSquares) + EPSILON),
        };
        break;
      }
    }

    const next = { x: p.x - lr * move.x, y: p.y - lr * move.y };
    const value = f(next);
    if (!Number.isFinite(next.x) || !Number.isFinite(next.y) || !(value <= limit)) {
      return { path, values, diverged: true };
    }
    p = next;
    path.push(p);
    values.push(value);
  }
  return { path, values, diverged: endedWorse(values) };
}
