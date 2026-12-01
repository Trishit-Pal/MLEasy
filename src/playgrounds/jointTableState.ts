// State and drawing data for the lesson "Random variables and expected value", part 2: a 2 x 3 joint table of counts.

import type { PlaygroundMessage } from '../components/plot/PlaygroundFrame';
import {
  conditionalMean,
  conditionalOnX,
  correlationOf,
  covarianceOf,
  independentTable,
  isIndependent,
  marginals,
  type Joint,
} from '../ml/randomVariable';

export const CARS = [1, 2] as const;
export const CHILDREN = [0, 1, 2] as const;
export const INITIAL_COUNTS: Joint = [
  [3, 6, 1],
  [1, 4, 5],
];
export const ZERO_COVARIANCE_COUNTS: Joint = [
  [1, 8, 1],
  [4, 2, 4],
];
export const MAX_COUNT = 99;

export type State = {
  counts: Joint;
  selectedRow: number;
};

export type Action =
  | { type: 'reset' }
  | { type: 'stepCell'; row: number; col: number; delta: -1 | 1 }
  | { type: 'selectRow'; row: number }
  | { type: 'useZeroCovariance' }
  | { type: 'makeIndependent' };

const cloneJoint = (counts: Joint): Joint => counts.map((row) => [...row]);

export const INITIAL: State = {
  counts: cloneJoint(INITIAL_COUNTS),
  selectedRow: 0,
};

const clampCount = (n: number): number => Math.min(MAX_COUNT, Math.max(0, Math.round(n)));

export function reduce(state: State, action: Action): State {
  switch (action.type) {
    case 'reset':
      return { counts: cloneJoint(INITIAL_COUNTS), selectedRow: 0 };
    case 'selectRow':
      return action.row in state.counts ? { ...state, selectedRow: action.row } : state;
    case 'stepCell': {
      const { row, col, delta } = action;
      if (!(row in state.counts) || !(col in state.counts[row])) return state;
      const current = state.counts[row][col];
      const next = clampCount(current + delta);
      if (next === current) return state;
      return {
        ...state,
        counts: state.counts.map((r, i) => (i === row ? r.map((c, j) => (j === col ? next : c)) : [...r])),
      };
    }
    case 'useZeroCovariance':
      return { ...state, counts: cloneJoint(ZERO_COVARIANCE_COUNTS) };
    case 'makeIndependent': {
      const table = independentTable(state.counts);
      return table ? { ...state, counts: table } : state;
    }
  }
}

export type View = {
  total: number;
  rowTotals: number[];
  colTotals: number[];
  marginalX: number[] | null;
  marginalY: number[] | null;
  jointChances: Joint | null;
  conditionalY: number[] | null;
  conditionalMeanY: number | null;
  independent: boolean | null;
  covariance: number | null;
  correlation: number | null;
  message: PlaygroundMessage | null;
};

const rowSum = (row: number[]): number => row.reduce((total, n) => total + n, 0);

function messageFor(total: number, selectedRowTotal: number, selectedCars: number, correlation: number | null): PlaygroundMessage | null {
  if (total === 0) {
    return {
      tone: 'warning',
      text: 'All cells are 0, so the chances, covariance, correlation and independence are not defined. Add at least one family.',
    };
  }
  if (selectedRowTotal === 0) {
    return {
      tone: 'info',
      text: `No family in the table has X = ${selectedCars}, so its conditional chances and conditional mean are not defined. Only one row has families, so the correlation is not defined too.`,
    };
  }
  if (correlation === null) {
    return {
      tone: 'info',
      text: 'Every family sits in one row or one column, so one variable has no spread and the correlation is not defined.',
    };
  }
  return null;
}

export function view(state: State): View {
  const { counts, selectedRow } = state;
  const rowTotals = counts.map(rowSum);
  const colTotals = CHILDREN.map((_, j) => counts.reduce((sum, row) => sum + row[j], 0));
  const total = rowSum(rowTotals);

  const m = marginals(counts);
  const jointChances = total > 0 ? counts.map((row) => row.map((n) => n / total)) : null;
  const conditionalY = conditionalOnX(counts, selectedRow);
  const xValues = [...CARS];
  const yValues = [...CHILDREN];
  const conditionalMeanY = conditionalMean(counts, selectedRow, yValues);
  const independent = isIndependent(counts);
  const covariance = covarianceOf(counts, xValues, yValues);
  const correlation = correlationOf(counts, xValues, yValues);

  return {
    total,
    rowTotals,
    colTotals,
    marginalX: m?.x ?? null,
    marginalY: m?.y ?? null,
    jointChances,
    conditionalY,
    conditionalMeanY,
    independent,
    covariance,
    correlation,
    message: messageFor(total, rowTotals[selectedRow] ?? 0, CARS[selectedRow], correlation),
  };
}
