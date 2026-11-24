// State and drawing data for the "Probability basics" lesson, part 2: the bell curve.

import { clamp, type Domain } from '../components/plot/geometry';
import type { PlotBar } from '../components/plot/Plot2D';
import type { Point } from '../ml/linearRegression';
import { histogram, normalPdf, probabilityBetween, sampleNormal } from '../ml/probability';

// wide enough for 3 spreads on both sides of the mean at the largest slider values (3 + 3 × 3 = 12)
export const BELL_X: Domain = [-12, 12];
export const MEAN_RANGE: Domain = [-3, 3];
export const SD_RANGE: Domain = [0.3, 3];
const CURVE_POINTS = 241;
const AREA_BAR = 0.1;
const HISTOGRAM_BIN = 0.5;

export type State = { mean: number; sd: number; a: number; b: number; samples: number; seed: number };
export type Action =
  | { type: 'reset' }
  | { type: 'setMean'; mean: number }
  | { type: 'setSd'; sd: number }
  | { type: 'setA'; a: number }
  | { type: 'setB'; b: number }
  | { type: 'setSamples'; samples: number }
  | { type: 'newSamples' };

export const INITIAL: State = { mean: 0, sd: 1, a: -1, b: 1, samples: 0, seed: 1 };

export function reduce(state: State, action: Action): State {
  switch (action.type) {
    case 'reset':
      return INITIAL;
    case 'setMean':
      return { ...state, mean: clamp(action.mean, MEAN_RANGE) };
    case 'setSd':
      return { ...state, sd: clamp(action.sd, SD_RANGE) }; // a spread of 0 would mean dividing by zero
    case 'setA':
      return { ...state, a: clamp(action.a, BELL_X) };
    case 'setB':
      return { ...state, b: clamp(action.b, BELL_X) };
    case 'setSamples':
      return { ...state, samples: Math.min(5000, Math.max(0, Math.round(action.samples))) };
    case 'newSamples':
      return { ...state, seed: state.seed + 1 };
  }
}

export type View = {
  curve: Point[];
  /** the smaller and the larger of the two bounds */
  low: number;
  high: number;
  /** thin bars under the curve between the bounds: together they are the shaded area */
  area: PlotBar[];
  /** the chance of a value between the bounds = the size of the shaded area */
  probability: number;
  /** bars for the random samples; empty when no samples are drawn */
  histogram: PlotBar[];
  /** the share of the samples that fell between the bounds; null without samples */
  sampleShare: number | null;
};

export function view(state: State): View {
  const { mean, sd } = state;
  const low = Math.min(state.a, state.b);
  const high = Math.max(state.a, state.b);

  const curve = Array.from({ length: CURVE_POINTS }, (_, i) => {
    const x = BELL_X[0] + ((BELL_X[1] - BELL_X[0]) * i) / (CURVE_POINTS - 1);
    return { x, y: normalPdf(x, mean, sd) };
  });

  const area: PlotBar[] = [];
  for (let left = low; left < high - 1e-9; left += AREA_BAR) {
    const width = Math.min(AREA_BAR, high - left);
    const middle = left + width / 2;
    area.push({ x: middle, width, height: normalPdf(middle, mean, sd), series: 1 });
  }

  const values = state.samples > 0 ? sampleNormal(state.samples, mean, sd, state.seed) : [];
  return {
    curve,
    low,
    high,
    area,
    probability: probabilityBetween(low, high, mean, sd),
    histogram: histogram(values, HISTOGRAM_BIN, [BELL_X[0], BELL_X[1]])
      .filter((bin) => bin.count > 0) // empty bins are not drawn
      .map((bin) => ({ x: bin.x, width: HISTOGRAM_BIN, height: bin.density, series: 5, faint: true })),
    sampleShare: values.length > 0 ? values.filter((v) => v >= low && v <= high).length / values.length : null,
  };
}
