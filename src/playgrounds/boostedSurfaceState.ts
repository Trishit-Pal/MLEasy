// State and drawing data for the gradient boosting lesson, part 2: two inputs. The sum of small trees as a surface in 3D.

import { linspace, type Domain } from '../components/plot/geometry';
import { boostedPredict, runGradientBoosting, stagedLoss, type BoostedModel } from '../ml/gradientBoosting';
import { whole } from './boostingState';
import { AGE_DOMAIN, PEOPLE, PEOPLE_ANSWERS, PEOPLE_INPUTS, SALARY_DOMAIN, STAIRS_GRID } from './stairsState';

export const SURFACE_ROUNDS_RANGE: Domain = [0, 50];
const SURFACE_SETTINGS = { learningRate: 0.3, maxDepth: 2 };

export type State = { rounds: number };
export type Action = { type: 'reset' } | { type: 'setRounds'; rounds: number };
export const INITIAL: State = { rounds: 5 };

export function reduce(state: State, action: Action): State {
  if (action.type === 'reset') return INITIAL;
  return { rounds: whole(action.rounds, SURFACE_ROUNDS_RANGE, state.rounds) };
}

/** All 50 trees. The slider only chooses how many of them are added up. */
export function computeModel(_state: State = INITIAL): BoostedModel {
  return runGradientBoosting(PEOPLE_INPUTS, PEOPLE_ANSWERS, { trees: SURFACE_ROUNDS_RANGE[1], ...SURFACE_SETTINGS });
}

export type View = {
  surface: { x: number[]; y: number[]; z: number[][]; points: { x: number; y: number; z: number }[] };
  /** mean squared error on the people */
  loss: number;
};

export function view(state: State, model: BoostedModel = computeModel(state)): View {
  const x = linspace(...AGE_DOMAIN, STAIRS_GRID);
  const y = linspace(...SALARY_DOMAIN, STAIRS_GRID);
  return {
    surface: { x, y, z: y.map((yy) => x.map((xx) => boostedPredict(model, { x: xx, y: yy }, state.rounds))), points: PEOPLE },
    loss: stagedLoss(model, PEOPLE_INPUTS, PEOPLE_ANSWERS)[state.rounds],
  };
}
