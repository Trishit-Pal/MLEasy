// State and view calculation for "Reading a regression table".

import { clamp, type Domain } from '../components/plot/geometry';
import type { Point } from '../ml/linearRegression';
import type { PlotLine, PlotPath, PlotPoint } from '../components/plot/Plot2D';
import { fitSimpleOlsInference, regressionBands } from '../ml/inference';

export type TablePreset = 'clean' | 'flat' | 'outlier';
export type BandMode = 'ci' | 'pi' | 'both';

export type State = {
  preset: TablePreset;
  bandMode: BandMode;
  confidence: 0.9 | 0.95 | 0.99;
  points: Point[];
  userAddedCount: number;
};

export type Action =
  | { type: 'reset' }
  | { type: 'setPreset'; preset: TablePreset }
  | { type: 'setBandMode'; bandMode: BandMode }
  | { type: 'setConfidence'; confidence: 0.9 | 0.95 | 0.99 }
  | { type: 'addPoint'; p: Point }
  | { type: 'movePoint'; index: number; p: Point };

export const PRESET_POINTS: Record<TablePreset, Point[]> = {
  clean: [
    { x: 1, y: 52 },
    { x: 2, y: 57 },
    { x: 3, y: 63 },
    { x: 4, y: 68 },
    { x: 5, y: 72 },
    { x: 6, y: 79 },
    { x: 7, y: 82 },
    { x: 8, y: 91 },
  ],
  flat: [
    { x: 1, y: 74 },
    { x: 2, y: 62 },
    { x: 3, y: 78 },
    { x: 4, y: 65 },
    { x: 5, y: 70 },
    { x: 6, y: 81 },
    { x: 7, y: 61 },
    { x: 8, y: 73 },
  ],
  outlier: [
    { x: 1, y: 52 },
    { x: 2, y: 57 },
    { x: 3, y: 63 },
    { x: 4, y: 68 },
    { x: 5, y: 72 },
    { x: 6, y: 79 },
    { x: 7, y: 82 },
    { x: 11, y: 54 },
  ],
};

export const X_DOMAIN: Domain = [0, 12];
export const Y_DOMAIN: Domain = [40, 105];
const MAX_POINTS = 14;

export const INITIAL: State = {
  preset: 'clean',
  bandMode: 'both',
  confidence: 0.95,
  points: PRESET_POINTS.clean,
  userAddedCount: 0,
};

export function reduce(state: State, action: Action): State {
  switch (action.type) {
    case 'reset':
      return INITIAL;
    case 'setPreset':
      return {
        ...state,
        preset: action.preset,
        points: PRESET_POINTS[action.preset],
        userAddedCount: 0,
      };
    case 'setBandMode':
      return { ...state, bandMode: action.bandMode };
    case 'setConfidence':
      return { ...state, confidence: action.confidence };
    case 'addPoint': {
      if (state.points.length >= MAX_POINTS) return state;
      const p = { x: clamp(action.p.x, X_DOMAIN), y: clamp(action.p.y, Y_DOMAIN) };
      return { ...state, points: [...state.points, p], userAddedCount: state.userAddedCount + 1 };
    }
    case 'movePoint': {
      if (action.index < 0 || action.index >= state.points.length) return state;
      const next = [...state.points];
      next[action.index] = { x: clamp(action.p.x, X_DOMAIN), y: clamp(action.p.y, Y_DOMAIN) };
      return { ...state, points: next };
    }
  }
}

export function view(state: State) {
  const xs = state.points.map((p) => p.x);
  const ys = state.points.map((p) => p.y);
  const fit = fitSimpleOlsInference(xs, ys, state.confidence)!;
  const xGrid = Array.from({ length: 49 }, (_, i) => (12 * i) / 48);
  const bands = regressionBands(xs, ys, xGrid, state.confidence)!;

  const lines: PlotLine[] = [
    { id: 'ols-line', w: fit.slope, b: fit.intercept, style: 'model', label: `Fit: y = ${fit.intercept.toFixed(1)} + ${fit.slope.toFixed(2)}x` },
  ];

  const paths: PlotPath[] = [];
  if (state.bandMode === 'ci' || state.bandMode === 'both') {
    paths.push(
      { id: 'ci-upper', points: bands.map((b) => ({ x: b.x, y: b.ciHigh })), series: 2, label: 'Mean CI band' },
      { id: 'ci-lower', points: bands.map((b) => ({ x: b.x, y: b.ciLow })), series: 2, label: '' },
    );
  }
  if (state.bandMode === 'pi' || state.bandMode === 'both') {
    paths.push(
      { id: 'pi-upper', points: bands.map((b) => ({ x: b.x, y: b.piHigh })), series: 1, label: 'Prediction band (single next point)', thin: true },
      { id: 'pi-lower', points: bands.map((b) => ({ x: b.x, y: b.piLow })), series: 1, label: '', thin: true },
    );
  }

  const baseLen = PRESET_POINTS[state.preset].length;
  const points: PlotPoint[] = state.points.map((p, idx) => ({
    x: p.x,
    y: p.y,
    kind: idx >= baseLen ? 'added' : 'data',
    series: idx >= baseLen ? 1 : 0,
    shape: idx >= baseLen ? 'diamond' : 'circle',
  }));

  return { fit, bands, lines, paths, points };
}
