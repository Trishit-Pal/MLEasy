// State and view calculation for "Hypothesis testing, power and multiple testing".

import { clamp, type Domain } from '../components/plot/geometry';
import type { PlotBar, PlotLine, PlotPath, PlotPoint } from '../components/plot/Plot2D';
import { simulateMultipleTests, zTestOneSample } from '../ml/inference';
import { normalPdf } from '../ml/probability';

export type HypothesisMode = 'single' | 'multiple';
export type AlphaLevel = 0.01 | 0.05 | 0.1;

export type State = {
  mode: HypothesisMode;
  alpha: AlphaLevel;
  xBar: number;
  n: number;
  totalTests: number;
  trueEffects: number;
  seed: number;
};

export type Action =
  | { type: 'reset' }
  | { type: 'setMode'; mode: HypothesisMode }
  | { type: 'setAlpha'; alpha: AlphaLevel }
  | { type: 'setXBar'; xBar: number }
  | { type: 'setN'; n: number }
  | { type: 'setTotalTests'; totalTests: number }
  | { type: 'setTrueEffects'; trueEffects: number }
  | { type: 'resample' };

export const MU0 = 50;
export const SIGMA = 10;
export const XBAR_RANGE: Domain = [48, 58];
export const N_RANGE: Domain = [10, 80];
export const TOTAL_TESTS_RANGE: Domain = [20, 80];
export const EFFECT_Z = 3.0;

export const INITIAL: State = {
  mode: 'single',
  alpha: 0.05,
  xBar: 54,
  n: 25,
  totalTests: 40,
  trueEffects: 6,
  seed: 11,
};

export function reduce(state: State, action: Action): State {
  switch (action.type) {
    case 'reset':
      return INITIAL;
    case 'setMode':
      return { ...state, mode: action.mode };
    case 'setAlpha':
      return { ...state, alpha: action.alpha };
    case 'setXBar':
      return Number.isFinite(action.xBar) ? { ...state, xBar: clamp(action.xBar, XBAR_RANGE) } : state;
    case 'setN':
      return Number.isFinite(action.n) ? { ...state, n: Math.round(clamp(action.n, N_RANGE)) } : state;
    case 'setTotalTests': {
      if (!Number.isFinite(action.totalTests)) return state;
      const totalTests = Math.round(clamp(action.totalTests, TOTAL_TESTS_RANGE));
      return { ...state, totalTests, trueEffects: Math.min(totalTests, state.trueEffects) };
    }
    case 'setTrueEffects':
      return Number.isFinite(action.trueEffects)
        ? { ...state, trueEffects: Math.round(clamp(action.trueEffects, [0, Math.min(20, state.totalTests)])) }
        : state;
    case 'resample':
      return { ...state, seed: state.seed + 1 };
  }
}

export function viewSingle(state: State) {
  const res = zTestOneSample({
    xBar: state.xBar,
    mu0: MU0,
    sigma: SIGMA,
    n: state.n,
    alpha: state.alpha,
  });

  const minX = Math.min(MU0 - 4 * res.se, state.xBar - 4 * res.se);
  const maxX = Math.max(MU0 + 4 * res.se, state.xBar + 4 * res.se);
  const steps = 100;
  const nullCurve: { x: number; y: number }[] = [];
  const altCurve: { x: number; y: number }[] = [];
  for (let i = 0; i <= steps; i++) {
    const x = minX + ((maxX - minX) * i) / steps;
    nullCurve.push({ x, y: normalPdf(x, MU0, res.se) });
    altCurve.push({ x, y: normalPdf(x, state.xBar, res.se) });
  }

  const peakY = normalPdf(MU0, MU0, res.se);
  const [lowCrit, highCrit] = res.criticalBounds;
  const tailBars: PlotBar[] = [];
  const binCount = 64;
  const binWidth = (maxX - minX) / binCount;
  for (let i = 0; i < binCount; i++) {
    const x = minX + (i + 0.5) * binWidth;
    if (x <= lowCrit || x >= highCrit) {
      tailBars.push({
        x,
        width: binWidth * 0.96,
        height: normalPdf(x, MU0, res.se),
        series: 1,
        faint: true,
      });
    }
  }

  const paths: PlotPath[] = [
    { id: 'null-dist', points: nullCurve, series: 0, label: `Null H₀: mean = ${MU0}` },
    { id: 'alt-dist', points: altCurve, series: 2, label: `Shifted mean = ${state.xBar.toFixed(1)}` },
    { id: 'high-crit', points: [{ x: highCrit, y: 0 }, { x: highCrit, y: peakY * 0.85 }], series: 1, label: `α = ${state.alpha} cutoff`, thin: true },
    { id: 'low-crit', points: [{ x: lowCrit, y: 0 }, { x: lowCrit, y: peakY * 0.85 }], series: 1, label: '', thin: true },
  ];
  const points: PlotPoint[] = [
    { x: state.xBar, y: 0, series: 3, shape: 'diamond', ring: true },
  ];

  return {
    res,
    beta: 1 - res.power,
    rejectNull: res.pValue <= state.alpha,
    xDomain: [minX, maxX] as Domain,
    yDomain: [0, peakY * 1.15] as Domain,
    paths,
    bars: tailBars,
    points,
  };
}

export function viewMultiple(state: State) {
  const sim = simulateMultipleTests({
    totalTests: state.totalTests,
    trueEffects: state.trueEffects,
    effectSizeZ: EFFECT_Z,
    alpha: state.alpha,
    seed: state.seed,
  });

  const bonfCut = state.alpha / state.totalTests;
  const lines: PlotLine[] = [
    { id: 'bonf-line', w: 0, b: bonfCut, style: 'ghost', label: `Bonferroni α / m = ${bonfCut.toFixed(4)}` },
    { id: 'bh-line', w: state.alpha / state.totalTests, b: 0, style: 'best', label: `Benjamini-Hochberg (i/m) × ${state.alpha}` },
  ];
  const points: PlotPoint[] = sim.rows.map((row) => ({
    x: row.rank,
    y: row.pValue,
    series: row.isTrueEffect ? 0 : 1,
    shape: row.isTrueEffect ? 'circle' : 'cross',
  }));

  return {
    sim,
    bonfCut,
    lines,
    points,
    xDomain: [0, state.totalTests + 1] as Domain,
    yDomain: [0, 0.35] as Domain,
  };
}
