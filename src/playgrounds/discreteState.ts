// State and drawing data for the lesson "Bernoulli, binomial, geometric and Poisson": one playground in which you pick a
// distribution, move its numbers, and read its bars, its mean, its variance and the chance of "at most k".

import { clamp, type Domain } from '../components/plot/geometry';
import type { PlotBar, PlotPath, PlotPoint } from '../components/plot/Plot2D';
import { short } from '../components/plot/format';
import { chanceAtMost, meanOf, pmfBars, poissonPmf, varianceOfDistribution, type Discrete } from '../ml/distributions';

export type Kind = Discrete['kind'];

export type State = {
  kind: Kind;
  /** Tries of the binomial. */
  n: number;
  /** Chance of success of one try: Bernoulli, binomial and geometric share this slider. */
  p: number;
  /** Average events per interval of the Poisson. */
  rate: number;
  /** The "at most k" of the shaded bars. */
  k: number;
  /** Draw the Poisson with the same mean on the binomial. */
  compare: boolean;
};

export type Action =
  | { type: 'reset' }
  | { type: 'setKind'; kind: Kind }
  | { type: 'setN'; n: number }
  | { type: 'setP'; p: number }
  | { type: 'setRate'; rate: number }
  | { type: 'setK'; k: number }
  | { type: 'setCompare'; compare: boolean };

export const N_RANGE: Domain = [1, 100];
export const P_RANGE: Domain = [0, 1];
/** A geometric chance of 0 would never end, so its slider starts at 0.01. */
export const GEOMETRIC_P_RANGE: Domain = [0.01, 1];
export const RATE_RANGE: Domain = [0.1, 30];

export const INITIAL: State = { kind: 'binomial', n: 10, p: 0.3, rate: 3, k: 3, compare: false };

export const pRangeOf = (kind: Kind): Domain => (kind === 'geometric' ? GEOMETRIC_P_RANGE : P_RANGE);

export function distributionOf(state: State): Discrete {
  switch (state.kind) {
    case 'bernoulli':
      return { kind: 'bernoulli', p: state.p };
    case 'binomial':
      return { kind: 'binomial', n: state.n, p: state.p };
    case 'geometric':
      return { kind: 'geometric', p: state.p };
    case 'poisson':
      return { kind: 'poisson', rate: state.rate };
  }
}

/** The first and the last k that has a bar. */
function kRangeOf(state: State): Domain {
  const { bars } = pmfBars(distributionOf(state));
  return [bars[0].k, bars[bars.length - 1].k];
}

/** The state with k brought inside the bars. */
function fitted(state: State): State {
  const k = clamp(state.k, kRangeOf(state));
  return k === state.k ? state : { ...state, k };
}

const isNumber = (x: number): boolean => Number.isFinite(x);
const toStep = (value: number, step: number): number => Math.round(value / step) * step;

export function reduce(state: State, action: Action): State {
  switch (action.type) {
    case 'reset':
      return INITIAL;
    case 'setKind': {
      if (action.kind === state.kind) return state;
      const kind = action.kind;
      return fitted({ ...state, kind, p: clamp(state.p, pRangeOf(kind)) });
    }
    case 'setN': {
      if (state.kind !== 'binomial' || !isNumber(action.n)) return state;
      const n = clamp(Math.round(action.n), N_RANGE);
      return n === state.n ? state : fitted({ ...state, n });
    }
    case 'setP': {
      if (state.kind === 'poisson' || !isNumber(action.p)) return state;
      // two decimals, like the slider: 0.3 stays 0.3 and does not become 0.30000000000000004
      const p = clamp(Number(toStep(action.p, 0.01).toFixed(2)), pRangeOf(state.kind));
      return p === state.p ? state : fitted({ ...state, p });
    }
    case 'setRate': {
      if (state.kind !== 'poisson' || !isNumber(action.rate)) return state;
      const rate = clamp(Number(toStep(action.rate, 0.1).toFixed(1)), RATE_RANGE);
      return rate === state.rate ? state : fitted({ ...state, rate });
    }
    case 'setK': {
      if (!isNumber(action.k)) return state;
      const k = clamp(Math.round(action.k), kRangeOf(state));
      return k === state.k ? state : { ...state, k };
    }
    case 'setCompare':
      return action.compare === state.compare ? state : { ...state, compare: action.compare };
  }
}

export type View = {
  distribution: Discrete;
  bars: PlotBar[];
  /** The share of the chance beyond the last bar: below 0.000001, 0 when the last bar is the last value that can happen. */
  cutOff: number;
  /** The first and the last k that has a bar: the range of the k slider. */
  kRange: Domain;
  xDomain: Domain;
  yDomain: Domain;
  /** The mean and one spread each side of it, as lines. */
  marks: PlotPath[];
  mean: number;
  variance: number;
  spread: number;
  /** P(X = k) and P(X ≤ k) for the chosen k. */
  here: number;
  atMost: number;
  /** The Poisson with the same mean as the binomial, as dots on the bars; null on every other distribution or when switched off. */
  compare: { rate: number; points: PlotPoint[]; biggestGap: number } | null;
  readout: string;
};

const MANY_BARS = 60; // from here on the bars touch, so a long tail still reads as a shape

export function view(state: State): View {
  const distribution = distributionOf(state);
  const { bars: values, cutOff } = pmfBars(distribution);
  const first = values[0].k;
  const last = values[values.length - 1].k;
  const mean = meanOf(distribution);
  const variance = varianceOfDistribution(distribution);
  const spread = Math.sqrt(variance);
  const k = clamp(state.k, [first, last]);

  const width = values.length > MANY_BARS ? 1 : 0.7;
  const bars: PlotBar[] = values.map((value) => ({ x: value.k, width, height: value.chance, series: 0, faint: value.k > k }));

  const tallest = Math.max(...values.map((value) => value.chance));
  const yTop = Math.min(1.05, Math.max(0.05, tallest * 1.2));
  const xDomain: Domain = [first - 0.8, last + 0.8];
  const line = (id: string, x: number, series: number, label: string, thin = false): PlotPath => ({
    id,
    series,
    label,
    thin,
    points: [
      { x, y: 0 },
      { x, y: yTop },
    ],
  });
  const marks = [
    line('mean', mean, 2, `Mean = ${short(mean)}`),
    line('spread-low', mean - spread, 1, `Mean − one spread = ${short(mean - spread)}`, true),
    line('spread-high', mean + spread, 1, `Mean + one spread = ${short(mean + spread)}`, true),
  ];

  const here = values.find((value) => value.k === k)?.chance ?? 0;
  const atMost = chanceAtMost(distribution, k);

  let compare: View['compare'] = null;
  if (state.kind === 'binomial' && state.compare) {
    const rate = state.n * state.p;
    const points: PlotPoint[] = values.map((value) => ({ x: value.k, y: poissonPmf(value.k, rate), series: 1, shape: 'diamond' }));
    const biggestGap = Math.max(...values.map((value, i) => Math.abs(value.chance - points[i].y)));
    compare = { rate, points, biggestGap };
  }

  const tail = cutOff > 0 ? ' · below 0.000001 of the chance lies beyond the last bar and is not drawn' : '';
  const readout =
    `${values.length} ${values.length === 1 ? 'bar' : 'bars'} · chance in the bars adds up to 1${tail}` +
    ` · k = ${k}: chance of exactly k = ${short(here)}, chance of at most k = ${short(atMost)}`;

  return { distribution, bars, cutOff, kRange: [first, last], xDomain, yDomain: [0, yTop], marks, mean, variance, spread, here, atMost, compare, readout };
}
