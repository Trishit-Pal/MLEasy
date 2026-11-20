// A learner must not be able to pass the quizzes by always picking the same position.
// The lesson files often have the right answer second; the quiz shows the options in a fixed shuffled order.
import { readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, test } from 'vitest';
import { displayOrder } from '../../src/components/quizOrder';

const ROOT = join(__dirname, '..', '..', 'src', 'content', 'topics');
const lessons = readdirSync(ROOT).flatMap((section) =>
  readdirSync(join(ROOT, section))
    .filter((file) => file.endsWith('.mdx'))
    .map((file) => `${section}/${file}`),
);

type Question = { q: string; options: string[]; answer: number };

/** Reads the quiz of a lesson from its header (question, the four options, the number of the right one). */
function quizOf(lesson: string): Question[] {
  const header = readFileSync(join(ROOT, lesson), 'utf8').replace(/\r\n/g, '\n').split(/^---\s*$/m)[1];
  const unquote = (text: string) => text.trim().replace(/^"(.*)"$/, '$1');
  const questions: Question[] = [];
  for (const line of header.split('\n')) {
    if (line.startsWith('  - q: ')) questions.push({ q: unquote(line.slice(7)), options: [], answer: -1 });
    else if (questions.length > 0 && line.startsWith('      - ')) questions[questions.length - 1].options.push(unquote(line.slice(8)));
    else if (questions.length > 0 && line.startsWith('    answer: ')) questions[questions.length - 1].answer = Number(line.slice(12));
  }
  return questions;
}

describe('the order in which a quiz shows its options', () => {
  const question = { q: 'What does a tree ask?', options: ['One thing', 'Two things', 'Nothing', 'Everything'], answer: 0 };

  test('it is a reordering of the options: every option appears exactly once', () => {
    expect([...displayOrder(question)].sort()).toEqual([0, 1, 2, 3]);
  });

  test('it is always the same for the same question, so a class sees the same quiz every time', () => {
    expect(displayOrder(question)).toEqual(displayOrder({ ...question }));
  });

  test('options that are all numbers keep their order, so they stay sorted', () => {
    expect(displayOrder({ q: 'What is the Gini impurity?', options: ['0', '0.25', '0.5', '1'] })).toEqual([0, 1, 2, 3]);
    expect(displayOrder({ q: 'How often?', options: ['70%', 'About 78%', '100%', '34%'] })).toEqual([0, 1, 2, 3]);
    expect(displayOrder({ q: 'Which value?', options: ['−4', '−2', '−8', '0'] })).toEqual([0, 1, 2, 3]);
  });

  test('a question with fewer than two options is left as it is', () => {
    expect(displayOrder({ q: 'x', options: ['only'] })).toEqual([0]);
    expect(displayOrder({ q: 'x', options: [] })).toEqual([]);
  });
});

describe('over all the lessons', () => {
  const shown = lessons.map((lesson) => ({ lesson, positions: quizOf(lesson).map((question) => displayOrder(question).indexOf(question.answer)) }));

  test('every lesson has five questions with four options', () => {
    expect(lessons.length).toBeGreaterThanOrEqual(29);
    for (const lesson of lessons) {
      const quiz = quizOf(lesson);
      expect(quiz, lesson).toHaveLength(5);
      for (const question of quiz) expect(question.options, `${lesson}: ${question.q}`).toHaveLength(4);
    }
  });

  test.each(shown)('$lesson: the right answer is shown at two or more different positions', ({ positions }) => {
    expect(positions.every((position) => position >= 0 && position <= 3)).toBe(true);
    expect(new Set(positions).size).toBeGreaterThanOrEqual(2);
  });

  test('no position holds the right answer much more often than the others', () => {
    const all = shown.flatMap((entry) => entry.positions);
    for (const position of [0, 1, 2, 3]) {
      const share = all.filter((p) => p === position).length / all.length;
      expect(share, `position ${position + 1}`).toBeGreaterThan(0.15);
      expect(share, `position ${position + 1}`).toBeLessThan(0.36);
    }
  });
});
