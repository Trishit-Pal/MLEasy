// State and drawing data for the softmax regression lesson, part 1: three scores turned into three chances.

import { clamp, type Domain } from '../components/plot/geometry';
import type { PlotBar } from '../components/plot/Plot2D';
import { softmax } from '../ml/softmax';
import { chanceBars } from './softmaxState';

export const SCORE_RANGE: Domain = [-5, 5];
export type State = { scores: number[] };
export type Action = { type: 'reset' } | { type: 'setScore'; index: number; value: number };

/** The worked example of the lesson. */
export const INITIAL: State = { scores: [2, 1, 0] };

export function reduce(state: State, action: Action): State {
  if (action.type === 'reset') return INITIAL;
  const isKnown = Number.isInteger(action.index) && action.index >= 0 && action.index < state.scores.length;
  if (!isKnown || !Number.isFinite(action.value)) return state;
  return { scores: state.scores.map((score, i) => (i === action.index ? clamp(action.value, SCORE_RANGE) : score)) };
}

export type View = {
  chances: number[];
  /** e to the power of each score: the step between the scores and the chances */
  powers: number[];
  /** the class with the biggest chance */
  winner: number;
  bars: PlotBar[];
};

export function view(state: State): View {
  const chances = softmax(state.scores);
  return {
    chances,
    powers: state.scores.map((score) => Math.exp(score)),
    winner: chances.reduce((best, value, k) => (value > chances[best] ? k : best), 0),
    bars: chanceBars(chances),
  };
}
