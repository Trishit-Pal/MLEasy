// State and drawing data for "Uniform, exponential, gamma and beta": curve, draggable bounds, shaded area,
// pale sample bars, and mean/variance/spread/chance tiles.

import { clamp, type Domain } from '../components/plot/geometry';
import { percentTo1, short } from '../components/plot/format';
import type { PlotBar } from '../components/plot/Plot2D';
import {
  chanceBetween,
  continuousDomain,
  curveOf,
  densityOf,
  meanOfContinuous,
  sampleContinuous,
  varianceOfContinuous,
  type Continuous,
} from '../ml/distributions';
import type { Point } from '../ml/linearRegression';
import { histogram } from '../ml/probability';

export type ContinuousKind = Continuous['kind'];

export const UNIFORM_RANGE: Domain = [-5, 5];
export const UNIFORM_MIN_GAP = 0.1;
export const RATE_RANGE: Domain = [0.2, 3];
export const GAMMA_SHAPE_RANGE: Domain = [1, 10];
export const BETA_RANGE: Domain = [1, 20];
export const SAMPLES_MAX = 2000;

export type State = {
  kind: ContinuousKind;
  /** Lower and upper ends of the uniform range. */
  a: number;
  b: number;
  /** Rate parameter lambda for exponential and gamma. */
  rate: number;
  /** Shape parameter for gamma (at least 1). */
  shape: number;
  /** Alpha and beta parameters for the beta distribution (at least 1). */
  betaA: number;
  betaB: number;
  /** Two draggable bounds on the x-axis. */
  low: number;
  high: number;
  /** Number of random draws shown as pale bars (0 = none). */
  samples: number;
  seed: number;
};

export type Action =
  | { type: 'reset' }
  | { type: 'setKind'; kind: ContinuousKind }
  | { type: 'setA'; a: number }
  | { type: 'setB'; b: number }
  | { type: 'setRate'; rate: number }
  | { type: 'setShape'; shape: number }
  | { type: 'setBetaA'; a: number }
  | { type: 'setBetaB'; b: number }
  | { type: 'setLow'; value: number }
  | { type: 'setHigh'; value: number }
  | { type: 'setSamples'; samples: number }
  | { type: 'newSamples' };

export const INITIAL: State = {
  kind: 'exponential',
  a: 0,
  b: 4,
  rate: 1,
  shape: 3,
  betaA: 2,
  betaB: 5,
  low: 0,
  high: 1,
  samples: 0,
  seed: 1,
};

export type ShapeState = Omit<State, 'low' | 'high'>;

export function distributionOf(state: ShapeState): Continuous {
  switch (state.kind) {
    case 'uniform':
      return { kind: 'uniform', a: state.a, b: state.b };
    case 'exponential':
      return { kind: 'exponential', rate: state.rate };
    case 'gamma':
      return { kind: 'gamma', shape: state.shape, rate: state.rate };
    case 'beta':
      return { kind: 'beta', a: state.betaA, b: state.betaB };
  }
}

const round1 = (x: number) => Math.round(x * 10) / 10;
const round2 = (x: number) => Math.round(x * 100) / 100;

export function defaultBounds(c: Continuous): [number, number] {
  switch (c.kind) {
    case 'uniform':
      return [round2(c.a + (c.b - c.a) * 0.25), round2(c.a + (c.b - c.a) * 0.75)];
    case 'exponential':
      return [0, round2(1 / c.rate)];
    case 'gamma': {
      const mean = c.shape / c.rate;
      return [round2(Math.max(0, mean * 0.5)), round2(mean * 1.5)];
    }
    case 'beta':
      return [0.1, 0.5];
  }
}

function fitBounds(state: State): State {
  const domain = continuousDomain(distributionOf(state));
  const low = round2(clamp(state.low, domain));
  const high = round2(clamp(state.high, domain));
  return low === state.low && high === state.high ? state : { ...state, low, high };
}

export function reduce(state: State, action: Action): State {
  switch (action.type) {
    case 'reset':
      return INITIAL;
    case 'setKind': {
      if (action.kind === state.kind) return state;
      const next = { ...state, kind: action.kind };
      const [low, high] = defaultBounds(distributionOf(next));
      return { ...next, low, high };
    }
    case 'setA': {
      if (state.kind !== 'uniform' || !Number.isFinite(action.a)) return state;
      const a = round1(clamp(action.a, [UNIFORM_RANGE[0], round1(state.b - UNIFORM_MIN_GAP)]));
      return a === state.a ? state : { ...state, a };
    }
    case 'setB': {
      if (state.kind !== 'uniform' || !Number.isFinite(action.b)) return state;
      const b = round1(clamp(action.b, [round1(state.a + UNIFORM_MIN_GAP), UNIFORM_RANGE[1]]));
      return b === state.b ? state : { ...state, b };
    }
    case 'setRate': {
      if ((state.kind !== 'exponential' && state.kind !== 'gamma') || !Number.isFinite(action.rate)) return state;
      const rate = round1(clamp(action.rate, RATE_RANGE));
      return rate === state.rate ? state : fitBounds({ ...state, rate });
    }
    case 'setShape': {
      if (state.kind !== 'gamma' || !Number.isFinite(action.shape)) return state;
      const shape = Math.round(clamp(action.shape, GAMMA_SHAPE_RANGE) * 2) / 2;
      return shape === state.shape ? state : fitBounds({ ...state, shape });
    }
    case 'setBetaA': {
      if (state.kind !== 'beta' || !Number.isFinite(action.a)) return state;
      const betaA = Math.round(clamp(action.a, BETA_RANGE));
      return betaA === state.betaA ? state : { ...state, betaA };
    }
    case 'setBetaB': {
      if (state.kind !== 'beta' || !Number.isFinite(action.b)) return state;
      const betaB = Math.round(clamp(action.b, BETA_RANGE));
      return betaB === state.betaB ? state : { ...state, betaB };
    }
    case 'setLow': {
      if (!Number.isFinite(action.value)) return state;
      const low = round2(clamp(action.value, continuousDomain(distributionOf(state))));
      return low === state.low ? state : { ...state, low };
    }
    case 'setHigh': {
      if (!Number.isFinite(action.value)) return state;
      const high = round2(clamp(action.value, continuousDomain(distributionOf(state))));
      return high === state.high ? state : { ...state, high };
    }
    case 'setSamples': {
      if (!Number.isFinite(action.samples)) return state;
      const samples = Math.min(SAMPLES_MAX, Math.max(0, Math.round(action.samples)));
      return samples === state.samples ? state : { ...state, samples };
    }
    case 'newSamples':
      return { ...state, seed: state.seed + 1 };
  }
}

export type ShapeView = {
  distribution: Continuous;
  xDomain: Domain;
  yDomain: Domain;
  curve: Point[];
  values: number[];
  histogram: PlotBar[];
  mean: number;
  variance: number;
  spread: number;
  pdf: (x: number) => number;
};

export type BoundsView = {
  low: number;
  high: number;
  area: PlotBar[];
  probability: number;
  sampleShare: number | null;
  readout: string;
};

export type View = Omit<ShapeView, 'values' | 'pdf'> & BoundsView;

export function shapeView(state: ShapeState): ShapeView {
  const distribution = distributionOf(state);
  const xDomain = continuousDomain(distribution);
  const pdf = densityOf(distribution);
  const curve = curveOf(distribution, 241);

  const values = state.samples > 0 ? sampleContinuous(distribution, state.samples, state.seed) : [];
  const binWidth = (xDomain[1] - xDomain[0]) / 25;
  const hist = histogram(values, binWidth, xDomain)
    .filter((bin) => bin.count > 0)
    .map((bin) => ({ x: bin.x, width: binWidth, height: bin.density, series: 5, faint: true }));

  const peak = Math.max(...curve.map((p) => p.y), ...hist.map((bar) => bar.height));
  const yDomain: Domain = [0, Math.max(0.5, peak * 1.12)];

  const mean = meanOfContinuous(distribution);
  const variance = varianceOfContinuous(distribution);
  const spread = Math.sqrt(variance);

  return { distribution, xDomain, yDomain, curve, values, histogram: hist, mean, variance, spread, pdf };
}

export function boundsView(state: Pick<State, 'low' | 'high' | 'samples'>, shape: ShapeView): BoundsView {
  const { distribution, xDomain, values, pdf } = shape;
  const low = Math.min(state.low, state.high);
  const high = Math.max(state.low, state.high);

  const area: PlotBar[] = [];
  if (distribution.kind === 'uniform') {
    const left = Math.max(low, distribution.a);
    const right = Math.min(high, distribution.b);
    if (right > left) {
      area.push({ x: (left + right) / 2, width: right - left, height: pdf((left + right) / 2), series: 1 });
    }
  } else {
    const step = (xDomain[1] - xDomain[0]) / 80;
    for (let left = low; left < high - 1e-9; left += step) {
      const width = Math.min(step, high - left);
      const middle = left + width / 2;
      area.push({ x: middle, width, height: pdf(middle), series: 1 });
    }
  }

  const probability = chanceBetween(distribution, low, high);
  const sampleShare = values.length > 0 ? values.filter((v) => v >= low && v <= high).length / values.length : null;
  const inRange = sampleShare === null ? null : Math.round(sampleShare * state.samples);

  const readout =
    `Chance between ${short(low)} and ${short(high)} = ${percentTo1(probability)}` +
    (inRange !== null ? ` · ${inRange} of ${state.samples} random values (${percentTo1(sampleShare ?? 0)}) landed inside` : '');

  return { low, high, area, probability, sampleShare, readout };
}

export function view(state: State): View {
  const { values: _values, pdf: _pdf, ...shape } = shapeView(state);
  return { ...shape, ...boundsView(state, { ...shape, values: _values, pdf: _pdf }) };
}
