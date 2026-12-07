// State and view calculation for "Time series: stationarity, autocorrelation and forecasting".

import { clamp, type Domain } from '../components/plot/geometry';
import type { PlotBar, PlotPath, PlotPoint } from '../components/plot/Plot2D';
import {
  chronologicalSplit,
  forecastMae,
  generateTimeSeries,
  movingAverageForecast,
  naiveForecast,
  sampleAutocorrelation,
  type TimeSeriesKind,
} from '../ml/advanced';

export type State = {
  kind: TimeSeriesKind;
  phi: number;
  window: number;
};

export type Action =
  | { type: 'reset' }
  | { type: 'setKind'; kind: TimeSeriesKind }
  | { type: 'setPhi'; phi: number }
  | { type: 'setWindow'; window: number };

export const SERIES_LENGTH = 60;
export const TEST_HORIZON = 12;
export const MAX_LAG = 12;
export const PHI_RANGE: Domain = [-0.8, 0.95];
export const WINDOW_RANGE: Domain = [2, 8];

export const INITIAL: State = {
  kind: 'ar1',
  phi: 0.7,
  window: 4,
};

export function reduce(state: State, action: Action): State {
  switch (action.type) {
    case 'reset':
      return INITIAL;
    case 'setKind':
      return state.kind === action.kind ? state : { ...state, kind: action.kind };
    case 'setPhi':
      return Number.isFinite(action.phi) ? { ...state, phi: clamp(action.phi, PHI_RANGE) } : state;
    case 'setWindow':
      return Number.isFinite(action.window) ? { ...state, window: Math.round(clamp(action.window, WINDOW_RANGE)) } : state;
  }
}

export function view(state: State) {
  const series = generateTimeSeries(state.kind, SERIES_LENGTH, state.phi, 0.08, 17);
  const { train, test } = chronologicalSplit(series, TEST_HORIZON);
  const splitIndex = train.length;
  const naive = naiveForecast(train, test.length);
  const ma = movingAverageForecast(train, state.window, test.length);
  const naiveMae = forecastMae(test, naive);
  const maMae = forecastMae(test, ma);
  const acf = sampleAutocorrelation(series, MAX_LAG);
  const acfBound = 1.96 / Math.sqrt(SERIES_LENGTH);

  const minVal = Math.min(...series);
  const maxVal = Math.max(...series);
  const pad = Math.max(0.4, (maxVal - minVal) * 0.15);
  const seriesYDomain: Domain = [minVal - pad, maxVal + pad];

  const seriesPaths: PlotPath[] = [
    {
      id: 'train-series',
      points: train.map((y, idx) => ({ x: idx + 1, y })),
      series: 0,
      label: 'Past (training window)',
    },
    {
      id: 'test-series',
      points: [
        { x: splitIndex, y: train[train.length - 1] ?? 0 },
        ...test.map((y, idx) => ({ x: splitIndex + idx + 1, y })),
      ],
      series: 1,
      label: 'Future (held-out by time)',
    },
    {
      id: 'naive-forecast',
      points: naive.map((y, idx) => ({ x: splitIndex + idx + 1, y })),
      series: 2,
      label: 'Naive forecast (last value)',
      thin: true,
    },
    {
      id: 'ma-forecast',
      points: ma.map((y, idx) => ({ x: splitIndex + idx + 1, y })),
      series: 3,
      label: `${state.window}-step moving average`,
      thin: true,
    },
    {
      id: 'split-marker',
      points: [
        { x: splitIndex + 0.5, y: seriesYDomain[0] },
        { x: splitIndex + 0.5, y: seriesYDomain[1] },
      ],
      series: 5,
      label: 'Time split',
      thin: true,
    },
  ];

  const seriesPoints: PlotPoint[] = [
    { x: splitIndex, y: train[train.length - 1] ?? 0, series: 0, shape: 'circle', ring: true },
  ];

  const acfBars: PlotBar[] = acf.map((r, i) => ({
    x: i + 1,
    width: 0.55,
    height: r,
    series: Math.abs(r) > acfBound ? 1 : 0,
  }));

  const acfPaths: PlotPath[] = [
    {
      id: 'acf-zero',
      points: [
        { x: 0.5, y: 0 },
        { x: MAX_LAG + 0.5, y: 0 },
      ],
      series: 5,
      label: 'Zero line',
      thin: true,
    },
    {
      id: 'acf-upper',
      points: [
        { x: 0.5, y: acfBound },
        { x: MAX_LAG + 0.5, y: acfBound },
      ],
      series: 2,
      label: '95% noise band',
      thin: true,
    },
    {
      id: 'acf-lower',
      points: [
        { x: 0.5, y: -acfBound },
        { x: MAX_LAG + 0.5, y: -acfBound },
      ],
      series: 2,
      label: 'Lower noise band',
      thin: true,
    },
  ];

  const stationaryLabel =
    state.kind === 'ar1'
      ? 'Stationary (constant mean & spread)'
      : state.kind === 'trend'
        ? 'Non-stationary (drifting mean)'
        : state.kind === 'seasonal'
          ? 'Periodic (repeating cycle)'
          : 'Non-stationary (wandering random walk)';

  return {
    splitIndex,
    lag1Acf: acf[0] ?? 0,
    acfBound,
    naiveMae,
    maMae,
    stationaryLabel,
    seriesYDomain,
    seriesPaths,
    seriesPoints,
    acfBars,
    acfPaths,
  };
}
