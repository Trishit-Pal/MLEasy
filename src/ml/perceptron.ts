// The perceptron: one neuron with a step, and the classic rule that teaches it.
// It looks at one point after the other. A point that is on the wrong side moves the line towards it.

import type { Labelled } from './classData';
import type { Point } from './linearRegression';

export const MAX_EPOCHS = 30;

export type PerceptronStep = {
  /** the weights of the two inputs and the bias after this step */
  w: [number, number];
  b: number;
  /** the number of the point that was looked at; -1 for the start */
  point: number;
  wasWrong: boolean;
  /** which pass over the data this step belongs to (1, 2, …); 0 for the start */
  epoch: number;
};

export type PerceptronRun = {
  steps: PerceptronStep[];
  /** how many points were wrong in each pass over the data */
  mistakesPerEpoch: number[];
  /** true when a whole pass was made without a mistake */
  converged: boolean;
};

/** The output of the neuron: 1 when the weighted sum is 0 or more, else 0. */
export function perceptronOutput(w: [number, number], b: number, p: Point): number {
  return w[0] * p.x + w[1] * p.y + b >= 0 ? 1 : 0;
}

/**
 * Runs the perceptron rule from weights of 0, point by point in the order of the data.
 * Group 1 is one side; every other group counts as 0. It stops after a pass without a mistake, or after `epochs` passes.
 */
export function runPerceptron(points: Labelled[], options: { learningRate: number; epochs: number }): PerceptronRun {
  const passes = Number.isFinite(options.epochs) ? Math.min(MAX_EPOCHS, Math.max(0, Math.round(options.epochs))) : 0;
  const rate = Number.isFinite(options.learningRate) ? options.learningRate : 0;
  let w: [number, number] = [0, 0];
  let b = 0;
  const steps: PerceptronStep[] = [{ w, b, point: -1, wasWrong: false, epoch: 0 }];
  const mistakesPerEpoch: number[] = [];
  if (points.length === 0) return { steps, mistakesPerEpoch, converged: false };

  for (let epoch = 1; epoch <= passes; epoch++) {
    let mistakes = 0;
    points.forEach((p, index) => {
      const answer = p.label === 1 ? 1 : 0;
      const error = answer - perceptronOutput(w, b, p); // 0 when right; +1 or -1 when wrong
      if (error !== 0) {
        mistakes++;
        w = [w[0] + rate * error * p.x, w[1] + rate * error * p.y];
        b += rate * error;
      }
      steps.push({ w, b, point: index, wasWrong: error !== 0, epoch });
    });
    mistakesPerEpoch.push(mistakes);
    if (mistakes === 0) return { steps, mistakesPerEpoch, converged: true };
  }
  return { steps, mistakesPerEpoch, converged: false };
}
