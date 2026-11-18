// State and results for the NumPy basics playground: two small arrays and one operation on them.
// The operations do in TypeScript exactly what the shown NumPy code does in Python.

import { mulberry32 } from '../ml/rng';

export const ARRAY_LENGTH = 5;
const LOWEST = -9;
const HIGHEST = 9;
/** The comparison operations ask "is the number bigger than this?" */
export const COMPARE_WITH = 3;

export type OperationId = 'add' | 'subtract' | 'multiply' | 'scale' | 'dot' | 'sum' | 'mean' | 'max' | 'compare' | 'filter';

type Result = number | number[] | boolean[];
type Operation = {
  label: string;
  /** the NumPy code that does this */
  code: string;
  explain: string;
  usesB: boolean;
  run(a: number[], b: number[]): Result;
};

export const OPERATIONS: Record<OperationId, Operation> = {
  add: {
    label: 'Add two arrays',
    code: 'a + b',
    explain: 'The matching numbers are added: the first with the first, the second with the second, and so on.',
    usesB: true,
    run: (a, b) => a.map((v, i) => v + b[i]),
  },
  subtract: {
    label: 'Subtract two arrays',
    code: 'a - b',
    explain: 'Each number of b is taken away from the matching number of a.',
    usesB: true,
    run: (a, b) => a.map((v, i) => v - b[i]),
  },
  multiply: {
    label: 'Multiply two arrays',
    code: 'a * b',
    explain: 'The matching numbers are multiplied. The result is again an array. (This is not the dot product.)',
    usesB: true,
    run: (a, b) => a.map((v, i) => v * b[i]),
  },
  scale: {
    label: 'Multiply an array by one number',
    code: 'a * 2',
    explain: 'Every number of the array is multiplied by 2. NumPy uses the single number for every position.',
    usesB: false,
    run: (a) => a.map((v) => v * 2),
  },
  dot: {
    label: 'Dot product',
    code: 'a @ b',
    explain: 'The matching numbers are multiplied, and then all the results are added. The answer is one number.',
    usesB: true,
    run: (a, b) => a.reduce((sum, v, i) => sum + v * b[i], 0),
  },
  sum: {
    label: 'Sum of an array',
    code: 'a.sum()',
    explain: 'All the numbers of the array are added together.',
    usesB: false,
    run: (a) => a.reduce((sum, v) => sum + v, 0),
  },
  mean: {
    label: 'Mean (average) of an array',
    code: 'a.mean()',
    explain: 'The sum of the numbers, divided by how many there are.',
    usesB: false,
    run: (a) => a.reduce((sum, v) => sum + v, 0) / a.length,
  },
  max: {
    label: 'Largest number of an array',
    code: 'a.max()',
    explain: 'The biggest number in the array.',
    usesB: false,
    run: (a) => Math.max(...a),
  },
  compare: {
    label: 'Ask a question about every number',
    code: `a > ${COMPARE_WITH}`,
    explain: `Every number is checked: is it bigger than ${COMPARE_WITH}? The result is an array of True and False.`,
    usesB: false,
    run: (a) => a.map((v) => v > COMPARE_WITH),
  },
  filter: {
    label: 'Keep only some of the numbers',
    code: `a[a > ${COMPARE_WITH}]`,
    explain: `Only the numbers that are bigger than ${COMPARE_WITH} are kept. The result can be shorter than a.`,
    usesB: false,
    run: (a) => a.filter((v) => v > COMPARE_WITH),
  },
};

export type State = { a: number[]; b: number[]; op: OperationId; seed: number };
export type Action =
  | { type: 'reset' }
  | { type: 'setOperation'; op: OperationId }
  | { type: 'setValue'; array: 'a' | 'b'; index: number; value: number }
  | { type: 'shuffle' };

export const INITIAL: State = { a: [1, 4, 2, 6, 3], b: [2, 1, 5, 2, 4], op: 'add', seed: 0 };

/** Whole numbers from -9 to 9 only; anything that is not a number becomes 0. */
function tidy(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return Math.min(HIGHEST, Math.max(LOWEST, Math.round(value)));
}

export function reduce(state: State, action: Action): State {
  switch (action.type) {
    case 'reset':
      return INITIAL;
    case 'setOperation':
      return { ...state, op: action.op };
    case 'setValue': {
      if (action.index < 0 || action.index >= ARRAY_LENGTH) return state;
      const next = state[action.array].map((v, i) => (i === action.index ? tidy(action.value) : v));
      return { ...state, [action.array]: next };
    }
    case 'shuffle': {
      const seed = state.seed + 1;
      const rand = mulberry32(seed);
      const digits = () => Array.from({ length: ARRAY_LENGTH }, () => Math.floor(rand() * 10));
      return { ...state, seed, a: digits(), b: digits() };
    }
  }
}

function asText(result: Result, isDecimal: boolean): string {
  if (typeof result === 'number') {
    const text = String(Number(result.toPrecision(6)));
    return isDecimal && Number.isInteger(result) ? `${text}.0` : text; // NumPy prints a whole decimal number as 3.0
  }
  // NumPy lines the entries up: each one is padded on the left to the width of the widest
  const entries = result.map((v) => (typeof v === 'boolean' ? (v ? 'True' : 'False') : String(v)));
  const width = Math.max(0, ...entries.map((entry) => entry.length));
  return `[${entries.map((entry) => entry.padStart(width)).join(' ')}]`;
}

export type View = {
  code: string;
  explain: string;
  usesB: boolean;
  /** the result, written the way NumPy prints it */
  resultText: string;
  /** one bar per position when the result has one value per position; otherwise null */
  resultBars: number[] | null;
};

export function view(state: State): View {
  const operation = OPERATIONS[state.op];
  const result = operation.run(state.a, state.b);
  const hasOnePerPosition = Array.isArray(result) && result.length === ARRAY_LENGTH && state.op !== 'filter';

  return {
    code: operation.code,
    explain: operation.explain,
    usesB: operation.usesB,
    resultText: asText(result, state.op === 'mean'), // a mean is a decimal number even when the inputs are whole
    resultBars: hasOnePerPosition ? (result as (number | boolean)[]).map((v) => Number(v)) : null,
  };
}
