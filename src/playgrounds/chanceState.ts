// State and drawing data for the "Probability basics" lesson, part 1: throwing a coin or a die many times.
// Part 2 (the bell curve) is in bellState.ts.

import type { Point } from '../ml/linearRegression';
import { simulate } from '../ml/probability';

export type ChanceKind = 'coin' | 'die';
export type State = { kind: ChanceKind; throws: number; seed: number };
export type Action =
  | { type: 'reset' }
  | { type: 'setKind'; kind: ChanceKind }
  | { type: 'setThrows'; throws: number }
  | { type: 'again' };

export const INITIAL: State = { kind: 'coin', throws: 100, seed: 1 };
export const MAX_THROWS = 2000;

export function reduce(state: State, action: Action): State {
  switch (action.type) {
    case 'reset':
      return INITIAL;
    case 'setKind':
      return { ...state, kind: action.kind };
    case 'setThrows':
      return { ...state, throws: Math.min(MAX_THROWS, Math.max(1, Math.round(action.throws))) };
    case 'again':
      return { ...state, seed: state.seed + 1 };
  }
}

export type View = {
  /** what we are watching for: "heads" for a coin, "a six" for a die */
  targetName: string;
  /** the true chance of the target */
  truth: number;
  /** after each throw: x = number of throws so far, y = share of them that hit the target */
  running: Point[];
  shareNow: number;
  hits: number;
  /** how often each outcome came up */
  counts: { label: string; count: number }[];
};

export function view(state: State): View {
  const outcomes = simulate(state.kind, state.throws, state.seed);
  const isCoin = state.kind === 'coin';
  const target = isCoin ? 1 : 6;

  let hits = 0;
  const running = outcomes.map((outcome, i) => {
    if (outcome === target) hits++;
    return { x: i + 1, y: hits / (i + 1) };
  });

  const faces = isCoin ? [0, 1] : [1, 2, 3, 4, 5, 6];
  const labelOf = (face: number) => (isCoin ? (face === 1 ? 'Heads' : 'Tails') : String(face));

  return {
    targetName: isCoin ? 'heads' : 'a six',
    truth: isCoin ? 0.5 : 1 / 6,
    running,
    shareNow: hits / outcomes.length,
    hits,
    counts: faces.map((face) => ({ label: labelOf(face), count: outcomes.filter((o) => o === face).length })),
  };
}
