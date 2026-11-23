// State of the "Which algorithm when?" chooser: a few questions, and a small table of rules that turns the
// answers into two or three lessons to read. Questions that do not matter after an earlier answer are hidden.

import { allTopics } from '../data/sections';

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

export type Suggestion = { slug: string; reason: string };
export type Rule = { id: string; when: Partial<State>; suggestions: Suggestion[] };

const TABLE_YES = { answers: 'yes', inputs: 'table' } as const;
const TABLE_NO = { answers: 'no', inputs: 'table' } as const;
const SMALL_TREE: Suggestion = { slug: 'trees/decision-tree', reason: 'A small tree is a list of yes-or-no questions that anyone can follow.' };
const PLAIN_NETWORK: Suggestion = {
  slug: 'neural/multi-layer-network',
  reason: 'A plain network is the next step. Real models for pictures and text add special layers that this site does not cover.',
};
const NETWORK_TRICKS: Suggestion = { slug: 'neural/training-tricks', reason: 'Networks on pictures or text need these tricks to learn well and not overfit.' };
const BOOSTING: Suggestion = { slug: 'trees/xgboost-lightgbm', reason: 'On big tables it is often the most accurate model, and it is built to be fast.' };

/** Exactly one rule fits every combination of the questions that are shown (the tests check it). */
export const RULES: Rule[] = [
  {
    id: 'media-number',
    when: { answers: 'yes', inputs: 'media', target: 'number' },
    suggestions: [
      { slug: 'regression/linear-regression', reason: 'Start here: turn each picture into its pixel values, or each text into word counts, and get a score to beat.' },
      PLAIN_NETWORK,
      NETWORK_TRICKS,
    ],
  },
  {
    id: 'media-group',
    when: { answers: 'yes', inputs: 'media', target: 'group' },
    suggestions: [
      { slug: 'classification/logistic-regression', reason: 'Start here: turn each picture into its pixel values, or each text into word counts, and get a score to beat.' },
      { slug: 'classification/naive-bayes', reason: 'For text it is a classic fast first model: it counts how often each word appears in each group, as in spam filters.' },
      PLAIN_NETWORK,
    ],
  },
  {
    id: 'media-without-answers',
    when: { answers: 'no', inputs: 'media' },
    suggestions: [
      { slug: 'unsupervised/pca', reason: 'It squeezes the many pixel or word columns into a few that keep most of the spread.' },
      { slug: 'unsupervised/tsne-umap', reason: 'It draws a map where similar pictures or texts sit close together.' },
      { slug: 'unsupervised/k-means', reason: 'After PCA has squeezed the columns, k-means can look for groups of similar pictures or texts.' },
    ],
  },
  {
    id: 'number-explained',
    when: { ...TABLE_YES, target: 'number', explain: 'yes' },
    suggestions: [
      { slug: 'regression/linear-regression', reason: 'Each weight says how much the answer changes when one input grows by 1.' },
      { slug: 'regression/ridge-lasso', reason: 'Lasso sets the weights of unhelpful inputs to 0, so fewer inputs are left to explain.' },
      SMALL_TREE,
    ],
  },
  {
    id: 'number-few-rows',
    when: { ...TABLE_YES, target: 'number', explain: 'no', rows: 'few' },
    suggestions: [
      { slug: 'regression/linear-regression', reason: 'Start here: it is fast, and every better model must beat it.' },
      { slug: 'regression/ridge-lasso', reason: 'With few rows, a penalty keeps the weights small and stops overfitting.' },
      { slug: 'trees/random-forest', reason: 'It follows curved patterns on small tables and needs little tuning.' },
    ],
  },
  {
    id: 'number-many-rows',
    when: { ...TABLE_YES, target: 'number', explain: 'no', rows: 'many' },
    suggestions: [
      { slug: 'regression/linear-regression', reason: 'Start here: it trains in seconds even on a million rows, and gives a score to beat.' },
      BOOSTING,
      { slug: 'neural/multi-layer-network', reason: 'With many rows, a network has enough examples to learn a complex pattern.' },
    ],
  },
  {
    id: 'group-explained',
    when: { ...TABLE_YES, target: 'group', explain: 'yes' },
    suggestions: [
      { slug: 'classification/logistic-regression', reason: 'Each weight shows which way an input pushes the chance of a group.' },
      SMALL_TREE,
      { slug: 'classification/naive-bayes', reason: 'It shows how much each input, such as one word, counts for each group.' },
    ],
  },
  {
    id: 'group-few-rows',
    when: { ...TABLE_YES, target: 'group', explain: 'no', rows: 'few' },
    suggestions: [
      { slug: 'classification/logistic-regression', reason: 'Start here: it is fast, gives a chance for each group, and is a score to beat.' },
      { slug: 'classification/support-vector-machines', reason: 'On small tables a kernel can draw a curved border with a wide margin.' },
      { slug: 'classification/k-nearest-neighbours', reason: 'It needs no training and works well with few rows and few inputs.' },
    ],
  },
  {
    id: 'group-many-rows',
    when: { ...TABLE_YES, target: 'group', explain: 'no', rows: 'many' },
    suggestions: [
      { slug: 'classification/logistic-regression', reason: 'Start here: it trains fast even on a million rows, and gives a score to beat.' },
      BOOSTING,
      { slug: 'trees/random-forest', reason: 'It is accurate with almost no tuning, and its trees can be trained at the same time.' },
    ],
  },
  {
    id: 'unusual',
    when: { ...TABLE_NO, goal: 'unusual' },
    suggestions: [
      { slug: 'unsupervised/anomaly-detection', reason: 'It gives every example a score for how unusual it is.' },
      { slug: 'unsupervised/dbscan', reason: 'It marks points that sit alone in empty areas as noise.' },
    ],
  },
  {
    id: 'map',
    when: { ...TABLE_NO, goal: 'map' },
    suggestions: [
      { slug: 'unsupervised/pca', reason: 'Start here: it is fast and shows the two directions with the most spread.' },
      { slug: 'unsupervised/tsne-umap', reason: 'It keeps close neighbours close, so groups show up clearly on the map.' },
    ],
  },
  {
    id: 'groups-few-rows',
    when: { ...TABLE_NO, goal: 'groups', rows: 'few' },
    suggestions: [
      { slug: 'unsupervised/k-means', reason: 'Start here: it is simple and fast, but you must choose the number of groups.' },
      { slug: 'unsupervised/hierarchical-clustering', reason: 'The tree of merges shows the groups at every size, and a few thousand rows are no problem.' },
      { slug: 'unsupervised/gaussian-mixtures', reason: 'It finds groups shaped like stretched ovals and says how sure it is for each point.' },
    ],
  },
  {
    id: 'groups-many-rows',
    when: { ...TABLE_NO, goal: 'groups', rows: 'many' },
    suggestions: [
      { slug: 'unsupervised/k-means', reason: 'Start here: it stays fast on many rows, but you must choose the number of groups.' },
      { slug: 'unsupervised/dbscan', reason: 'It finds groups of any shape and does not need the number of groups.' },
    ],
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

export function view(state: State) {
  const rule = matchingRules(state)[0];
  return {
    questions: QUESTIONS.filter((q) => q.applies(state)),
    suggestions: (rule?.suggestions ?? []).map((s) => ({ ...s, title: TITLES.get(s.slug) ?? s.slug })),
  };
}
