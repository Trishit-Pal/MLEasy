// State and drawing data for the lesson "Random variables and expected value", part 1: a die that can be loaded.

import { short } from '../components/plot/format';
import { clamp, type Domain } from '../components/plot/geometry';
import type { PlotBar, PlotPath, PlotPoint } from '../components/plot/Plot2D';
import type { Point } from '../ml/linearRegression';
import { average } from '../ml/probability';
import { cdfOf, drawFrom, expectedValue, varianceOf, type Pmf } from '../ml/randomVariable';

export type DieKind = 'fair' | 'loaded' | 'two-dice';
export type ThrowCount = 10 | 100 | 1000;

export type State = {
  kind: DieKind;
  /** How much chance moves from 1 towards 6 (0 = fair, 1 = a second 6 instead of the 1). */
  load: number;
  throws: number[];
  seed: number;
};

export type Action =
  | { type: 'reset' }
  | { type: 'setKind'; kind: DieKind }
  | { type: 'setLoad'; load: number }
  | { type: 'throw'; count: ThrowCount };

export const LOAD_RANGE: Domain = [0, 1];
export const INITIAL: State = { kind: 'fair', load: 0.5, throws: [], seed: 1 };

const TWO_DICE_COUNTS = [1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1];

export function pmfFor(kind: DieKind, load: number): Pmf {
  if (kind === 'two-dice') {
    return TWO_DICE_COUNTS.map((count, i) => ({ value: i + 2, chance: count / 36 }));
  }
  const effectiveLoad = kind === 'loaded' ? clamp(load, LOAD_RANGE) : 0;
  return [1, 2, 3, 4, 5, 6].map((value) => {
    const chance = value === 1 ? (1 - effectiveLoad) / 6 : value === 6 ? (1 + effectiveLoad) / 6 : 1 / 6;
    return { value, chance };
  });
}

export function reduce(state: State, action: Action): State {
  switch (action.type) {
    case 'reset':
      return INITIAL;
    case 'setKind':
      return action.kind === state.kind ? state : { ...state, kind: action.kind, throws: [] };
    case 'setLoad': {
      if (!Number.isFinite(action.load)) return state;
      const nextLoad = clamp(action.load, LOAD_RANGE);
      return nextLoad === state.load ? state : { ...state, load: nextLoad, throws: [] };
    }
    case 'throw': {
      const pmf = pmfFor(state.kind, state.load);
      const throws = drawFrom(pmf, action.count, state.seed) ?? [];
      return { ...state, throws, seed: state.seed + 1 };
    }
  }
}

export type ShapeView = {
  pmf: Pmf;
  pmfBars: PlotBar[];
  cdfSteps: Point[];
  cdfDots: PlotPoint[];
  meanLine: PlotPath;
  xDomain: Domain;
  yDomainPmf: Domain;
  mean: number;
  variance: number;
  spread: number;
  pmfSum: number;
};

export type ThrowsView = {
  throwCount: number;
  throwAverage: number | null;
  readout: string;
};

export type View = ShapeView & ThrowsView;

export function shapeView(kind: DieKind, load: number): ShapeView {
  const pmf = pmfFor(kind, load);
  const cdf = cdfOf(pmf)!;
  const mean = expectedValue(pmf)!;
  const variance = varianceOf(pmf)!;
  const spread = Math.sqrt(variance);
  const pmfSum = pmf.reduce((total, item) => total + item.chance, 0);

  const isTwo = kind === 'two-dice';
  const xDomain: Domain = isTwo ? [1.3, 12.7] : [0.3, 6.7];
  const yMaxPmf = isTwo ? 0.22 : 0.4;
  const yDomainPmf: Domain = [0, yMaxPmf];

  const pmfBars: PlotBar[] = pmf.map((item) => ({ x: item.value, width: 0.65, height: item.chance, series: 0 }));
  const meanLine: PlotPath = {
    id: 'expected-value',
    series: 2,
    label: `Expected value E[X] = ${short(mean)}`,
    points: [
      { x: mean, y: 0 },
      { x: mean, y: yMaxPmf },
    ],
  };

  const cdfSteps: Point[] = [{ x: xDomain[0], y: 0 }];
  let previous = 0;
  for (const step of cdf) {
    cdfSteps.push({ x: step.value, y: previous }, { x: step.value, y: step.chance });
    previous = step.chance;
  }
  cdfSteps.push({ x: xDomain[1], y: 1 });

  const cdfDots: PlotPoint[] = cdf.map((step) => ({ x: step.value, y: step.chance, series: 0, shape: 'circle' }));

  return {
    pmf,
    pmfBars,
    cdfSteps,
    cdfDots,
    meanLine,
    xDomain,
    yDomainPmf,
    mean,
    variance,
    spread,
    pmfSum,
  };
}

export function throwsView(throws: number[], shape: Pick<ShapeView, 'pmf' | 'pmfSum' | 'mean'>): ThrowsView {
  const throwCount = throws.length;
  const throwAverage = throwCount > 0 ? average(throws) : null;
  const readout =
    throwAverage === null
      ? `The ${shape.pmf.length} bars add up to ${short(shape.pmfSum)} · True E[X] = ${short(shape.mean)} · Press a throw button to compare an average of throws.`
      : `Average of ${throwCount.toLocaleString('en-US')} throws = ${short(throwAverage)} · True E[X] = ${short(shape.mean)} (gap ${short(Math.abs(throwAverage - shape.mean))})`;

  return {
    throwCount,
    throwAverage,
    readout,
  };
}

export function view(state: State): View {
  const shape = shapeView(state.kind, state.load);
  return { ...shape, ...throwsView(state.throws, shape) };
}
