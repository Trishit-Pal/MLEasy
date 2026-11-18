// State and drawing data for the two playgrounds of the "Probability basics" lesson:
// throwing a coin or a die many times, and the bell curve.

import { clamp, type Domain } from '../components/plot/geometry';
import type { PlotBar } from '../components/plot/Plot2D';
import type { Point } from '../ml/linearRegression';
import { histogram, normalPdf, probabilityBetween, sampleNormal, simulate } from '../ml/probability';

// ---------- Part 1: coin and die ----------

export type ChanceKind = 'coin' | 'die';
export type ChanceState = { kind: ChanceKind; throws: number; seed: number };
export type ChanceAction =
  | { type: 'reset' }
  | { type: 'setKind'; kind: ChanceKind }
  | { type: 'setThrows'; throws: number }
  | { type: 'again' };

export const CHANCE_INITIAL: ChanceState = { kind: 'coin', throws: 100, seed: 1 };
export const MAX_THROWS = 2000;

export function reduceChance(state: ChanceState, action: ChanceAction): ChanceState {
  switch (action.type) {
    case 'reset':
      return CHANCE_INITIAL;
    case 'setKind':
      return { ...state, kind: action.kind };
    case 'setThrows':
      return { ...state, throws: Math.min(MAX_THROWS, Math.max(1, Math.round(action.throws))) };
    case 'again':
      return { ...state, seed: state.seed + 1 };
  }
}

export type ChanceView = {
  /** what we are watching for: "heads" for a coin, "a six" for a die */
  targetName: string;
  /** the true chance of the target */
  truth: number;
  /** after each throw: x = number of throws so far, y = share of them that hit the target */
  running: Point[];
  shareNow: number;
  hits: number;
  /** how often each outcome came up */
  counts: { label: string; count: number }[];
};

export function chanceView(state: ChanceState): ChanceView {
  const outcomes = simulate(state.kind, state.throws, state.seed);
  const isCoin = state.kind === 'coin';
  const target = isCoin ? 1 : 6;

  let hits = 0;
  const running = outcomes.map((outcome, i) => {
    if (outcome === target) hits++;
    return { x: i + 1, y: hits / (i + 1) };
  });

  const faces = isCoin ? [0, 1] : [1, 2, 3, 4, 5, 6];
  const labelOf = (face: number) => (isCoin ? (face === 1 ? 'Heads' : 'Tails') : String(face));

  return {
    targetName: isCoin ? 'heads' : 'a six',
    truth: isCoin ? 0.5 : 1 / 6,
    running,
    shareNow: hits / outcomes.length,
    hits,
    counts: faces.map((face) => ({ label: labelOf(face), count: outcomes.filter((o) => o === face).length })),
  };
}

// ---------- Part 2: the bell curve ----------

// wide enough for 3 spreads on both sides of the mean at the largest slider values (3 + 3 × 3 = 12)
export const BELL_X: Domain = [-12, 12];
export const MEAN_RANGE: Domain = [-3, 3];
export const SD_RANGE: Domain = [0.3, 3];
const CURVE_POINTS = 241;
const AREA_BAR = 0.1;
const HISTOGRAM_BIN = 0.5;

export type BellState = { mean: number; sd: number; a: number; b: number; samples: number; seed: number };
export type BellAction =
  | { type: 'reset' }
  | { type: 'setMean'; mean: number }
  | { type: 'setSd'; sd: number }
  | { type: 'setA'; a: number }
  | { type: 'setB'; b: number }
  | { type: 'setSamples'; samples: number }
  | { type: 'newSamples' };

export const BELL_INITIAL: BellState = { mean: 0, sd: 1, a: -1, b: 1, samples: 0, seed: 1 };

export function reduceBell(state: BellState, action: BellAction): BellState {
  switch (action.type) {
    case 'reset':
      return BELL_INITIAL;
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

export type BellView = {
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

export function bellView(state: BellState): BellView {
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
