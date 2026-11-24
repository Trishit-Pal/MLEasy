// State of the "Which algorithm when?" chooser: a few questions, and a small table of rules (chooserRules.ts) that turns
// the answers into two or three lessons to read. Questions that do not matter after an earlier answer are hidden.

import { allTopics } from '../data/sections';
import { RULES, type Rule, type Suggestion } from './chooserRules';

export type QuestionId = 'answers' | 'inputs' | 'target' | 'explain' | 'goal' | 'rows';
export type State = Record<QuestionId, string>;
export type Action = { type: 'reset' } | { type: 'answer'; question: QuestionId; value: string };

export type Question = {
  id: QuestionId;
  text: string;
  options: { value: string; label: string }[];
  /** false when an earlier answer makes this question pointless */
  applies(state: State): boolean;
};

const isTable = (s: State) => s.inputs === 'table';

export const QUESTIONS: Question[] = [
  {
    id: 'answers',
    text: 'Do you have the right answer for each example?',
    options: [
      { value: 'yes', label: 'Yes, every example has its answer' },
      { value: 'no', label: 'No, I only have the examples' },
    ],
    applies: () => true,
  },
  {
    id: 'inputs',
    text: 'What are the inputs?',
    options: [
      { value: 'table', label: 'A table: numbers and categories in columns' },
      { value: 'media', label: 'Pictures, sound or text' },
    ],
    applies: () => true,
  },
  {
    id: 'target',
    text: 'Is the answer a number or a group?',
    options: [
      { value: 'number', label: 'A number, such as a price' },
      { value: 'group', label: 'A group, such as "spam" or "not spam"' },
    ],
    applies: (s) => s.answers === 'yes',
  },
  {
    id: 'explain',
    text: 'Must people be able to see why the model gives an answer?',
    options: [
      { value: 'yes', label: 'Yes, it must be easy to explain' },
      { value: 'no', label: 'No, being right matters most' },
    ],
    applies: (s) => s.answers === 'yes' && isTable(s),
  },
  {
    id: 'goal',
    text: 'What do you want to find?',
    options: [
      { value: 'groups', label: 'Groups of similar examples' },
      { value: 'unusual', label: 'Examples that are unusual' },
      { value: 'map', label: 'A picture of the data in two dimensions' },
    ],
    applies: (s) => s.answers === 'no' && isTable(s),
  },
  {
    id: 'rows',
    text: 'How many rows (examples) do you have?',
    options: [
      { value: 'few', label: 'Fewer than 10,000' },
      { value: 'many', label: '10,000 or more' },
    ],
    applies: (s) => isTable(s) && ((s.answers === 'yes' && s.explain === 'no') || (s.answers === 'no' && s.goal === 'groups')),
  },
];

export const INITIAL: State = { answers: 'yes', inputs: 'table', target: 'number', explain: 'no', goal: 'groups', rows: 'few' };

export function reduce(state: State, action: Action): State {
  if (action.type === 'reset') return INITIAL;
  const question = QUESTIONS.find((q) => q.id === action.question);
  if (!question?.options.some((o) => o.value === action.value)) return state;
  return { ...state, [action.question]: action.value };
}

/** The rules whose conditions all hold for the questions that are shown. */
export function matchingRules(state: State): Rule[] {
  const shown = QUESTIONS.filter((q) => q.applies(state));
  const isShown = (id: string) => shown.some((q) => q.id === id);
  return RULES.filter((rule) => Object.entries(rule.when).every(([id, value]) => isShown(id) && state[id as QuestionId] === value));
}

const TITLES = new Map(allTopics().map((t) => [t.slug, t.title]));

export type View = {
  /** the questions that are shown for these answers */
  questions: Question[];
  suggestions: (Suggestion & { title: string })[];
};

export function view(state: State): View {
  const rule = matchingRules(state)[0];
  return {
    questions: QUESTIONS.filter((q) => q.applies(state)),
    suggestions: (rule?.suggestions ?? []).map((s) => ({ ...s, title: TITLES.get(s.slug) ?? s.slug })),
  };
}
