import { existsSync } from 'node:fs';
import { describe, expect, test } from 'vitest';
import { allTopics } from '../../src/data/sections';
import { RULES } from '../../src/playgrounds/chooserRules';
import { INITIAL, QUESTIONS, matchingRules, reduce, view, type Action, type State } from '../../src/playgrounds/chooserState';

function after(...actions: Action[]): State {
  return actions.reduce(reduce, INITIAL);
}

/** Every way to fill in all the questions, hidden ones included. */
function everyCombination(): State[] {
  return QUESTIONS.reduce<State[]>(
    (states, question) => states.flatMap((state) => question.options.map((option) => ({ ...state, [question.id]: option.value }))),
    [INITIAL],
  );
}

const SLUGS = new Set(allTopics().map((t) => t.slug));
const hasLesson = (slug: string) => existsSync(`src/content/topics/${slug}.mdx`);

describe('the chooser questions', () => {
  test('the start shows the first question and suggestions at once', () => {
    const shown = view(INITIAL);
    expect(shown.questions[0].id).toBe('answers');
    expect(shown.suggestions.length).toBeGreaterThanOrEqual(2);
  });

  test('"a number or a group?" is only asked when there are answers', () => {
    expect(view(INITIAL).questions.map((q) => q.id)).toContain('target');
    const noAnswers = view(after({ type: 'answer', question: 'answers', value: 'no' }));
    expect(noAnswers.questions.map((q) => q.id)).not.toContain('target');
    expect(noAnswers.questions.map((q) => q.id)).toContain('goal');
  });

  test('pictures or text skip the questions about tables, but still ask "a number or a group?"', () => {
    const ids = view(after({ type: 'answer', question: 'inputs', value: 'media' })).questions.map((q) => q.id);
    expect(ids).toEqual(['answers', 'inputs', 'target']);
    const noAnswers = after({ type: 'answer', question: 'inputs', value: 'media' }, { type: 'answer', question: 'answers', value: 'no' });
    expect(view(noAnswers).questions.map((q) => q.id)).toEqual(['answers', 'inputs']);
  });

  test('an answer that is not one of the options is ignored', () => {
    expect(after({ type: 'answer', question: 'rows', value: 'lots' })).toBe(INITIAL);
  });

  test('Reset brings back the start', () => {
    const changed = after(
      { type: 'answer', question: 'answers', value: 'no' },
      { type: 'answer', question: 'goal', value: 'unusual' },
    );
    expect(changed).not.toEqual(INITIAL);
    expect(reduce(changed, { type: 'reset' })).toEqual(INITIAL);
  });
});

describe('over every combination of answers', () => {
  const combinations = everyCombination();

  test('there are many combinations to check', () => {
    expect(combinations.length).toBe(QUESTIONS.reduce((n, q) => n * q.options.length, 1));
    expect(combinations.length).toBeGreaterThan(50);
  });

  test('exactly one rule fits each combination', () => {
    for (const state of combinations) expect(matchingRules(state), JSON.stringify(state)).toHaveLength(1);
  });

  test('each one ends in two or three lessons that exist, each with a reason', () => {
    for (const state of combinations) {
      const { suggestions } = view(state);
      expect(suggestions.length, JSON.stringify(state)).toBeGreaterThanOrEqual(2);
      expect(suggestions.length).toBeLessThanOrEqual(3);
      expect(new Set(suggestions.map((s) => s.slug)).size).toBe(suggestions.length);
      for (const s of suggestions) {
        expect(SLUGS.has(s.slug), s.slug).toBe(true);
        expect(hasLesson(s.slug), s.slug).toBe(true);
        expect(s.slug).not.toBe('wrap-up/full-project');
        expect(s.reason).toMatch(/^[A-Z].{10,}\.$/);
      }
    }
  });

  test('with answers, the first lesson is always a simple model to start with, never a network', () => {
    for (const state of combinations.filter((s) => s.answers === 'yes')) {
      const first = view(state).suggestions[0];
      expect(first.slug, JSON.stringify(state)).not.toMatch(/^neural\//);
      expect(first.reason, JSON.stringify(state)).toMatch(/^Start here|^Each weight/);
    }
  });

  test('pictures or text with a number get linear regression first, with a group logistic regression', () => {
    const media = (target: string) => view({ ...INITIAL, inputs: 'media', target }).suggestions.map((s) => s.slug);
    expect(media('number')[0]).toBe('regression/linear-regression');
    expect(media('group')[0]).toBe('classification/logistic-regression');
  });

  test('pictures or text without answers can also lead to groups (k-means)', () => {
    const slugs = view({ ...INITIAL, answers: 'no', inputs: 'media' }).suggestions.map((s) => s.slug);
    expect(slugs).toContain('unsupervised/k-means');
  });

  test('no rule is unreachable', () => {
    const used = new Set(combinations.map((state) => matchingRules(state)[0].id));
    expect([...used].sort()).toEqual(RULES.map((r) => r.id).sort());
  });

  test('every rule only names questions and options that exist', () => {
    for (const rule of RULES) {
      for (const [id, value] of Object.entries(rule.when)) {
        const question = QUESTIONS.find((q) => q.id === id);
        expect(question, `${rule.id}: ${id}`).toBeDefined();
        expect(question!.options.map((o) => o.value), `${rule.id}: ${id}`).toContain(value);
      }
    }
  });
});
