// State and view helpers for "A/B testing".

import { clamp, type Domain } from '../components/plot/geometry';
import type { PlotBar, PlotPath, PlotPoint } from '../components/plot/Plot2D';
import { abMdeForSampleSize, abSampleSizePerArm, twoProportionTest } from '../ml/experiments';
import { mulberry32 } from '../ml/rng';

export type AbMode = 'plan' | 'run';
export type PowerTarget = 0.8 | 0.9;

export type State = {
  mode: AbMode;
  p0: number;
  mde: number;
  alpha: 0.05 | 0.01;
  power: PowerTarget;
  trueLift: number;
  seed: number;
};

export type Action =
  | { type: 'reset' }
  | { type: 'setMode'; mode: AbMode }
  | { type: 'setP0'; p0: number }
  | { type: 'setMde'; mde: number }
  | { type: 'setAlpha'; alpha: 0.05 | 0.01 }
  | { type: 'setPower'; power: PowerTarget }
  | { type: 'setTrueLift'; trueLift: number }
  | { type: 'resample' };

export const P0_RANGE: Domain = [0.04, 0.3];
export const MDE_RANGE: Domain = [0.01, 0.08];
export const LIFT_RANGE: Domain = [-0.01, 0.05];

export const INITIAL: State = {
  mode: 'plan',
  p0: 0.1,
  mde: 0.02,
  alpha: 0.05,
  power: 0.8,
  trueLift: 0.022,
  seed: 19,
};

export function reduce(state: State, action: Action): State {
  switch (action.type) {
    case 'reset':
      return INITIAL;
    case 'setMode':
      return { ...state, mode: action.mode };
    case 'setP0':
      return Number.isFinite(action.p0) ? { ...state, p0: clamp(action.p0, P0_RANGE) } : state;
    case 'setMde':
      return Number.isFinite(action.mde) ? { ...state, mde: clamp(action.mde, MDE_RANGE) } : state;
    case 'setAlpha':
      return { ...state, alpha: action.alpha };
    case 'setPower':
      return { ...state, power: action.power };
    case 'setTrueLift':
      return Number.isFinite(action.trueLift) ? { ...state, trueLift: clamp(action.trueLift, LIFT_RANGE) } : state;
    case 'resample':
      return { ...state, seed: state.seed + 1 };
  }
}

export function viewPlan(state: State) {
  const sized = abSampleSizePerArm({ p0: state.p0, mde: state.mde, alpha: state.alpha, power: state.power });
  const halfMde = abSampleSizePerArm({ p0: state.p0, mde: state.mde / 2, alpha: state.alpha, power: state.power });
  const grid = Array.from({ length: 40 }, (_, i) => 0.01 + (0.07 * i) / 39);
  const curve = grid.map((d) => ({
    x: d * 100,
    y: abSampleSizePerArm({ p0: state.p0, mde: d, alpha: state.alpha, power: state.power }).nPerArm,
  }));
  const paths: PlotPath[] = [{ id: 'size-curve', points: curve, series: 0, label: 'Users needed per arm vs MDE' }];
  const points: PlotPoint[] = [{ x: state.mde * 100, y: sized.nPerArm, series: 1, shape: 'star', ring: true }];
  const mdeAt4k = abMdeForSampleSize({ nPerArm: 4000, p0: state.p0, alpha: state.alpha, power: state.power });

  return {
    sized,
    halfMde,
    ratio: halfMde.nPerArm / sized.nPerArm,
    mdeAt4k,
    paths,
    points,
    yMax: Math.max(...curve.map((c) => c.y), sized.nPerArm) * 1.08,
  };
}

export function viewRun(state: State) {
  const { nPerArm } = abSampleSizePerArm({ p0: state.p0, mde: state.mde, alpha: state.alpha, power: state.power });
  const rand = mulberry32(state.seed);
  const pTrueB = clamp(state.p0 + state.trueLift, [0.005, 0.99]);
  let kA = 0;
  let kB = 0;
  for (let i = 0; i < nPerArm; i++) {
    if (rand() < state.p0) kA += 1;
    if (rand() < pTrueB) kB += 1;
  }
  const test = twoProportionTest({ nA: nPerArm, kA, nB: nPerArm, kB });
  const bars: PlotBar[] = [
    { x: 1, width: 0.45, height: test.pA * 100, series: 0 },
    { x: 2, width: 0.45, height: test.pB * 100, series: test.pValue <= state.alpha && test.diff > 0 ? 2 : 1 },
  ];
  const paths: PlotPath[] = [
    { id: 'ci-diff', points: [{ x: 2, y: (test.pA + test.ci[0]) * 100 }, { x: 2, y: (test.pA + test.ci[1]) * 100 }], series: 3, label: '95% CI relative to control' },
  ];
  const verdict =
    test.pValue > state.alpha
      ? 'No clear winner (keep control or gather planned data)'
      : test.diff >= state.mde
        ? 'Ship treatment: statistically clear AND meets target MDE'
        : 'Statistically significant, but lift is smaller than practical MDE';

  return { nPerArm, kA, kB, test, bars, paths, verdict, yMax: Math.max(test.pA, test.pB, test.pA + test.ci[1]) * 115 + 2 };
}
