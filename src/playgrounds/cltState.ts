// State and drawing data for "Law of large numbers and the Central Limit Theorem":
// top graph shows the chosen population; bottom graph shows the distribution of sample averages
// drawn so far with the theoretical N(mu, sigma / sqrt(n)) bell curve overlaid.

import { clamp, linspace, type Domain } from '../components/plot/geometry';
import { short } from '../components/plot/format';
import type { PlotBar, PlotPath } from '../components/plot/Plot2D';
import { exponentialPdf } from '../ml/distributions';
import type { Point } from '../ml/linearRegression';
import { histogram, normalPdf } from '../ml/probability';
import { populationFacts, sampleMeans, standardError, type Population } from '../ml/sampling';

export const SAMPLE_SIZE_RANGE: Domain = [1, 100];
export const MAX_AVERAGES = 5000;

export type State = {
  population: Population;
  sampleSize: number;
  /** Sample averages accumulated since the last clear / parameter change (capped at 5,000). */
  means: number[];
  seed: number;
};

export type Action =
  | { type: 'reset' }
  | { type: 'clear' }
  | { type: 'setPopulation'; population: Population }
  | { type: 'setSampleSize'; sampleSize: number }
  | { type: 'draw'; howMany: number };

export const INITIAL: State = {
  population: 'skewed',
  sampleSize: 25,
  means: sampleMeans('skewed', 25, 200, 1),
  seed: 2,
};

export function reduce(state: State, action: Action): State {
  switch (action.type) {
    case 'reset':
      return INITIAL;
    case 'clear':
      return state.means.length === 0 ? state : { ...state, means: [] };
    case 'setPopulation':
      if (action.population === state.population) return state;
      return { ...state, population: action.population, means: [] };
    case 'setSampleSize': {
      if (!Number.isFinite(action.sampleSize)) return state;
      const sampleSize = Math.round(clamp(action.sampleSize, SAMPLE_SIZE_RANGE));
      if (sampleSize === state.sampleSize) return state;
      return { ...state, sampleSize, means: [] };
    }
    case 'draw': {
      if (!Number.isInteger(action.howMany) || action.howMany < 1) return state;
      const room = MAX_AVERAGES - state.means.length;
      if (room <= 0) return state;
      const count = Math.min(room, action.howMany);
      const added = sampleMeans(state.population, state.sampleSize, count, state.seed);
      return { ...state, means: [...state.means, ...added], seed: state.seed + 1 };
    }
  }
}

function domainOf(population: Population): Domain {
  switch (population) {
    case 'skewed':
      return [0, 5];
    case 'two-bumps':
      return [-1, 11];
    case 'die':
      return [0.5, 6.5];
    case 'rare-yes':
      return [-0.2, 1.2];
  }
}

function populationShape(population: Population): { xDomain: Domain; curve: Point[]; bars: PlotBar[] } {
  const xDomain = domainOf(population);
  if (population === 'skewed') {
    const curve = linspace(xDomain[0], xDomain[1], 181).map((x) => ({ x, y: exponentialPdf(x, 1) }));
    return { xDomain, curve, bars: [] };
  }
  if (population === 'two-bumps') {
    const curve = linspace(xDomain[0], xDomain[1], 181).map((x) => ({
      x,
      y: 0.5 * normalPdf(x, 2, 0.8) + 0.5 * normalPdf(x, 8, 0.8),
    }));
    return { xDomain, curve, bars: [] };
  }
  if (population === 'die') {
    const bars: PlotBar[] = [1, 2, 3, 4, 5, 6].map((x) => ({ x, width: 0.7, height: 1 / 6, series: 0 }));
    return { xDomain, curve: [], bars };
  }
  const bars: PlotBar[] = [
    { x: 0, width: 0.25, height: 0.9, series: 0 },
    { x: 1, width: 0.25, height: 0.1, series: 0 },
  ];
  return { xDomain, curve: [], bars };
}

export type BaseView = {
  xDomain: Domain;
  populationYDomain: Domain;
  populationCurve: Point[];
  populationBars: PlotBar[];
  populationMeanLine: PlotPath[];
  bellCurve: Point[];
  bellPeak: number;
  binWidth: number;
  trueMean: number;
  trueSe: number;
};

export type DrawsView = {
  sampleYDomain: Domain;
  sampleBars: PlotBar[];
  count: number;
  atCap: boolean;
  meanOfMeans: number | null;
  spreadOfMeans: number | null;
  notice: string | null;
  readout: string;
};

export type View = Omit<BaseView, 'bellPeak' | 'binWidth'> & DrawsView;

export function baseView(population: Population, sampleSize: number): BaseView {
  const { mean: trueMean, spread: trueSpread } = populationFacts(population);
  const trueSe = standardError(trueSpread, sampleSize);
  const { xDomain, curve: populationCurve, bars: populationBars } = populationShape(population);

  const popPeak = Math.max(0.4, ...populationCurve.map((p) => p.y), ...populationBars.map((b) => b.height));
  const populationYDomain: Domain = [0, popPeak * 1.15];
  const populationMeanLine: PlotPath[] = [
    {
      id: 'pop-mean',
      series: 2,
      label: `True mean μ = ${short(trueMean)}`,
      points: [
        { x: trueMean, y: 0 },
        { x: trueMean, y: populationYDomain[1] },
      ],
    },
  ];

  const bellCurve = linspace(xDomain[0], xDomain[1], 241).map((x) => ({ x, y: normalPdf(x, trueMean, trueSe) }));
  let bellPeak = 0.5;
  for (const p of bellCurve) if (p.y > bellPeak) bellPeak = p.y;
  const span = xDomain[1] - xDomain[0];
  const binWidth = Math.min(span / 28, Math.max(span / 120, trueSe * 0.4));

  return {
    xDomain,
    populationYDomain,
    populationCurve,
    populationBars,
    populationMeanLine,
    bellCurve,
    bellPeak,
    binWidth,
    trueMean,
    trueSe,
  };
}

export function drawsView(state: Pick<State, 'population' | 'sampleSize' | 'means'>, base: BaseView): DrawsView {
  const { xDomain, bellPeak, binWidth, trueMean, trueSe } = base;
  const sampleBars: PlotBar[] =
    state.means.length > 0
      ? histogram(state.means, binWidth, xDomain)
          .filter((bin) => bin.count > 0)
          .map((bin) => ({ x: bin.x, width: binWidth, height: bin.density, series: 1, faint: true }))
      : [];

  let samplePeak = bellPeak;
  for (const b of sampleBars) if (b.height > samplePeak) samplePeak = b.height;
  const sampleYDomain: Domain = [0, samplePeak * 1.12];

  const count = state.means.length;
  const atCap = count >= MAX_AVERAGES;
  const meanOfMeans = count > 0 ? state.means.reduce((a, b) => a + b, 0) / count : null;
  const spreadOfMeans =
    count > 0 && meanOfMeans !== null
      ? Math.sqrt(state.means.reduce((acc, v) => acc + (v - meanOfMeans) ** 2, 0) / count)
      : null;

  const notices: string[] = [];
  if (atCap) notices.push('5,000 averages kept (the cap). Press Start again to draw a fresh set.');
  if (state.population === 'rare-yes' && state.sampleSize === 1) {
    notices.push('With sample size 1 on Rare yes, each average is just one draw: 0 or 1, not a bell. Raise the sample size to average several draws together.');
  }
  const notice = notices.length > 0 ? notices.join(' ') : null;

  const readout =
    count === 0
      ? `0 of ${MAX_AVERAGES} averages drawn (n = ${state.sampleSize}). Press Draw 1, Draw 100 or Draw 1,000.`
      : `${count} of ${MAX_AVERAGES} averages drawn (n = ${state.sampleSize}) · average = ${short(meanOfMeans!)} (true μ = ${short(trueMean)}) · spread = ${short(spreadOfMeans!)} (theory σ/√n = ${short(trueSe)})`;

  return {
    sampleYDomain,
    sampleBars,
    count,
    atCap,
    meanOfMeans,
    spreadOfMeans,
    notice,
    readout,
  };
}

export function view(state: State): View {
  const { bellPeak: _bellPeak, binWidth: _binWidth, ...base } = baseView(state.population, state.sampleSize);
  return { ...base, ...drawsView(state, { ...base, bellPeak: _bellPeak, binWidth: _binWidth }) };
}
