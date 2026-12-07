// State and view helpers for "ROC, AUC and calibration".

import { clamp, type Domain } from '../components/plot/geometry';
import type { PlotLine, PlotPath, PlotPoint } from '../components/plot/Plot2D';
import {
  binaryLogLoss,
  brierScore,
  calibrationBins,
  precisionUnderPrevalence,
  rocAuc,
  scaleTemperature,
} from '../ml/experiments';

export type RocCalMode = 'calibration' | 'imbalance';

export type State = {
  mode: RocCalMode;
  temperature: number;
  prevalence: number;
};

export type Action =
  | { type: 'reset' }
  | { type: 'setMode'; mode: RocCalMode }
  | { type: 'setTemperature'; temp: number }
  | { type: 'setPrevalence'; prev: number };

export const Y_TRUE = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1];
export const P_OVERCONFIDENT = [0.02, 0.04, 0.08, 0.15, 0.82, 0.90, 0.12, 0.72, 0.86, 0.94, 0.97, 0.99];
export const TEMP_RANGE: Domain = [0.8, 3.0];
export const PREV_RANGE: Domain = [0.01, 0.5];

export const INITIAL: State = {
  mode: 'calibration',
  temperature: 1.0,
  prevalence: 0.5,
};

export function reduce(state: State, action: Action): State {
  switch (action.type) {
    case 'reset':
      return INITIAL;
    case 'setMode':
      return { ...state, mode: action.mode };
    case 'setTemperature':
      return Number.isFinite(action.temp) ? { ...state, temperature: clamp(action.temp, TEMP_RANGE) } : state;
    case 'setPrevalence':
      return Number.isFinite(action.prev) ? { ...state, prevalence: clamp(action.prev, PREV_RANGE) } : state;
  }
}

export function viewCalibration(state: State) {
  const scaled = scaleTemperature(P_OVERCONFIDENT, state.temperature);
  const auc = rocAuc(Y_TRUE, scaled);
  const brier = brierScore(Y_TRUE, scaled);
  const loss = binaryLogLoss(Y_TRUE, scaled);
  const bins = calibrationBins(Y_TRUE, scaled, 3);

  const lines: PlotLine[] = [
    { id: 'perfect-cal', w: 1, b: 0, style: 'ghost', label: 'Perfect calibration (y = x)' },
  ];
  const curvePts = bins.probPred.map((x, i) => ({ x, y: bins.probTrue[i] }));
  const paths: PlotPath[] = [
    { id: 'cal-curve', points: curvePts, series: 0, label: `Reliability curve (T = ${state.temperature.toFixed(1)})` },
  ];
  const points: PlotPoint[] = curvePts.map((pt) => ({ ...pt, series: 0, shape: 'circle', ring: true }));

  return { scaled, auc, brier, loss, bins, lines, paths, points };
}

export function viewImbalance(state: State) {
  const tpr = 0.9;
  const fpr = 0.05;
  const stats = precisionUnderPrevalence(tpr, fpr, state.prevalence);
  const grid = Array.from({ length: 50 }, (_, i) => 0.01 + (0.49 * i) / 49);
  const precCurve = grid.map((pv) => ({
    x: pv * 100,
    y: precisionUnderPrevalence(tpr, fpr, pv).precision * 100,
  }));
  const paths: PlotPath[] = [
    { id: 'prec-prev', points: precCurve, series: 1, label: 'Precision vs positive rate (%)' },
    { id: 'roc-flat', points: [{ x: 1, y: 92.5 }, { x: 50, y: 92.5 }], series: 0, label: 'ROC AUC stays invariant (~92.5%)', thin: true },
  ];
  const points: PlotPoint[] = [
    { x: state.prevalence * 100, y: stats.precision * 100, series: 1, shape: 'diamond', ring: true },
  ];
  return { stats, paths, points };
}
