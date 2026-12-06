// State and view helpers for "Choosing a test: t, chi-square and rank tests".

import { clamp, type Domain } from '../components/plot/geometry';
import type { PlotBar, PlotPath, PlotPoint } from '../components/plot/Plot2D';
import { chiSquareContingency2x2, mannWhitneyU, welchTTest } from '../ml/inference';

export type TestChoiceMode = 'continuous' | 'categorical';

export type State = {
  mode: TestChoiceMode;
  outlierBoost: number;
  shift: number;
};

export type Action =
  | { type: 'reset' }
  | { type: 'setMode'; mode: TestChoiceMode }
  | { type: 'setOutlierBoost'; boost: number }
  | { type: 'setShift'; shift: number };

export const BASE_GROUP_A = [18, 21, 19, 24, 20, 22];
export const BASE_GROUP_B = [14, 17, 15, 16, 18, 15];
export const OUTLIER_RANGE: Domain = [0, 35];
export const SHIFT_RANGE: Domain = [-8, 8];

export const INITIAL: State = {
  mode: 'continuous',
  outlierBoost: 0,
  shift: 0,
};

export function reduce(state: State, action: Action): State {
  switch (action.type) {
    case 'reset':
      return INITIAL;
    case 'setMode':
      return { ...state, mode: action.mode };
    case 'setOutlierBoost':
      return Number.isFinite(action.boost) ? { ...state, outlierBoost: Math.round(clamp(action.boost, OUTLIER_RANGE)) } : state;
    case 'setShift':
      return Number.isFinite(action.shift) ? { ...state, shift: Math.round(clamp(action.shift, SHIFT_RANGE)) } : state;
  }
}

export function viewContinuous(state: State) {
  const a = BASE_GROUP_A;
  const b = BASE_GROUP_B.map((v, idx) => (idx === 5 ? v + state.outlierBoost : v));
  const welch = welchTTest(a, b)!;
  const mw = mannWhitneyU(a, b)!;

  const points: PlotPoint[] = [
    ...a.map((v, idx) => ({ x: v, y: 2.1 + (idx % 2 === 0 ? 0.08 : -0.08), series: 0, shape: 'circle' as const })),
    ...b.map((v, idx) => ({
      x: v,
      y: 1.1 + (idx % 2 === 0 ? 0.08 : -0.08),
      series: idx === 5 && state.outlierBoost > 0 ? 1 : 2,
      shape: idx === 5 && state.outlierBoost > 0 ? ('diamond' as const) : ('square' as const),
    })),
  ];

  const paths: PlotPath[] = [
    { id: 'mean-a', points: [{ x: welch.meanA, y: 1.8 }, { x: welch.meanA, y: 2.4 }], series: 0, label: `Mean A = ${welch.meanA.toFixed(2)}` },
    { id: 'mean-b', points: [{ x: welch.meanB, y: 0.8 }, { x: welch.meanB, y: 1.4 }], series: 2, label: `Mean B = ${welch.meanB.toFixed(2)}` },
  ];

  const maxVal = Math.max(26, ...b) + 2;
  return {
    welch,
    mw,
    points,
    paths,
    xDomain: [12, maxVal] as Domain,
    yDomain: [0.5, 2.7] as Domain,
    disagrees: (welch.pValue > 0.05) !== (mw.pValue > 0.05),
  };
}

export function viewCategorical(state: State) {
  const aYes = 28 + state.shift;
  const bYes = 16 - state.shift;
  const table: [[number, number], [number, number]] = [
    [aYes, 40 - aYes],
    [bYes, 40 - bYes],
  ];
  const chi = chiSquareContingency2x2(table)!;
  const bars: PlotBar[] = [
    { x: 1, width: 0.35, height: aYes / 40, series: 0 },
    { x: 1.4, width: 0.35, height: chi.expected[0][0] / 40, series: 3, faint: true },
    { x: 2.4, width: 0.35, height: bYes / 40, series: 2 },
    { x: 2.8, width: 0.35, height: chi.expected[1][0] / 40, series: 3, faint: true },
  ];
  return { table, chi, bars };
}
