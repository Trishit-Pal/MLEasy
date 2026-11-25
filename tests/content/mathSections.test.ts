// The section "The math, one step at a time" of every lesson: each step that shows a displayed formula says where
// the formula comes from (or why it has its shape) before the formula, and explains it in words and with a small
// calculation after it. Lessons on NOT_YET are not converted yet; the last task of Milestone 8 deletes the list.
import { readdirSync, readFileSync } from 'node:fs';
import { describe, expect, test } from 'vitest';

const TOPICS = 'src/content/topics';

// The NumPy lesson calls its math section "The rules, one at a time".
const MATH_HEADING = /^## (The math, one step at a time|The rules, one at a time)[ \t]*$/m;
// A marker counts only where it starts a paragraph: at the start, after a blank line, or right under the heading.
const ORIGIN_MARKER = /(?:^|\n[ \t]*\n|^### [^\n]*\n)\*\*(?:Where it comes from|Why it has this shape)\.\*\*/;
const IN_WORDS = '<div class="in-words">';
const WITH_NUMBERS = /^\*\*With numbers\.\*\*/m;
const DISPLAYED_FORMULA = /\$\$[\s\S]*?\$\$/g;
const E_NOTATION = /\d(\.\d+)?e[-+−]?\d/i;
// Whole words in any letter case, also inside code: what a broken calculation prints.
const BAD_WORDS = /\b(nan|infinity|inf)\b/i;

/** Lessons (`section/name`) whose math section is not converted yet. */
const NOT_YET: string[] = [
  'classification/k-nearest-neighbours',
  'classification/logistic-regression',
  'classification/naive-bayes',
  'classification/softmax-regression',
  'classification/support-vector-machines',
  'core/feature-scaling',
  'core/hyperparameter-tuning',
  'core/metrics',
  'core/overfitting-underfitting',
  'core/train-test-split',
  'neural/backpropagation',
  'neural/multi-layer-network',
  'neural/perceptron',
  'neural/training-tricks',
  'optimization/adagrad-rmsprop',
  'optimization/adam',
  'optimization/gradient-descent',
  'optimization/learning-rate-schedules',
  'optimization/momentum',
  'optimization/stochastic-gradient-descent',
  'regression/linear-regression',
  'regression/polynomial-regression',
  'regression/ridge-lasso',
  'trees/adaboost',
  'trees/decision-tree',
  'trees/gradient-boosting',
  'trees/random-forest',
  'trees/xgboost-lightgbm',
  'unsupervised/anomaly-detection',
  'unsupervised/dbscan',
  'unsupervised/gaussian-mixtures',
  'unsupervised/hierarchical-clustering',
  'unsupervised/k-means',
  'unsupervised/pca',
  'unsupervised/tsne-umap',
];

/** The math section of a lesson, from its heading up to the next `## ` heading; null if it has none. */
function mathSection(text: string): string | null {
  const normalised = text.replace(/\r\n/g, '\n');
  const start = normalised.search(MATH_HEADING);
  if (start < 0) return null;
  const afterHeading = normalised.indexOf('\n', start) + 1;
  const next = normalised.slice(afterHeading).search(/^## /m);
  return next < 0 ? normalised.slice(start) : normalised.slice(start, afterHeading + next);
}

/** The steps of a section: the text from each `### ` heading to the next (text before the first one is "the start"). */
function steps(section: string): { heading: string; body: string }[] {
  const body = section.slice(section.indexOf('\n') + 1);
  return body.split(/^(?=### )/m).map((part) => {
    const isStep = part.startsWith('### ');
    return { heading: isStep ? part.slice(4, part.indexOf('\n')).trim() : '(the start of the section)', body: part };
  });
}

function withoutCode(text: string): string {
  return text.replace(/```[\s\S]*?```/g, '').replace(/`[^`\n]*`/g, '');
}

/** Everything that is missing in one math section; each message names the lesson, the step and what is missing. */
function mathProblems(lesson: string, section: string): string[] {
  const problems: string[] = [];
  const plain = withoutCode(section);
  const eNotation = plain.match(E_NOTATION);
  if (eNotation) problems.push(`${lesson}: the section shows the e-notation number "${eNotation[0]}…"`);
  const badWord = section.match(BAD_WORDS);
  if (badWord) problems.push(`${lesson}: the section contains the word "${badWord[0]}"`);

  for (const { heading, body } of steps(section)) {
    const formulas = [...body.matchAll(DISPLAYED_FORMULA)];
    if (formulas.length === 0) continue;
    const where = `${lesson} › ${heading}`;
    const first = formulas[0].index!;
    const last = formulas[formulas.length - 1];
    const afterLast = body.slice(last.index! + last[0].length);
    if (!ORIGIN_MARKER.test(body.slice(0, first))) {
      problems.push(`${where}: no "Where it comes from." or "Why it has this shape." before the first formula`);
    }
    if (!afterLast.includes(IN_WORDS)) problems.push(`${where}: no in-words block after the last formula`);
    if (!WITH_NUMBERS.test(afterLast)) problems.push(`${where}: no "With numbers." paragraph after the last formula`);
  }
  return problems;
}

const lessons = readdirSync(TOPICS, { recursive: true, encoding: 'utf8' })
  .filter((path) => path.endsWith('.mdx'))
  .map((path) => {
    const slug = path.replace(/\\/g, '/').replace(/\.mdx$/, '');
    return { slug, section: mathSection(readFileSync(`${TOPICS}/${path}`, 'utf8')) };
  })
  .sort((a, b) => a.slug.localeCompare(b.slug));
const withMath = lessons.filter((lesson) => lesson.section !== null);
const converted = withMath.filter((lesson) => !NOT_YET.includes(lesson.slug));

describe('the math-section checker', () => {
  const step = (parts: string[]) => ['## The math, one step at a time', '', '### 1. A step', '', ...parts, ''].join('\n');
  const origin = '**Where it comes from.** We add the two numbers.';
  const formula = '$$\nc = a + b\n$$';
  const inWords = '<div class="in-words">\n\n**In words:** c is a plus b.\n\n</div>';
  const withNumbers = '**With numbers.** $2 + 3 = 5$.';

  test('a complete step passes', () => {
    expect(mathProblems('demo/lesson', step([origin, formula, inWords, withNumbers]))).toEqual([]);
  });

  test('a derivation may show formulas of its own before the last one', () => {
    const section = step([origin, '$$\na = c - b\n$$', 'We moved b to the other side.', formula, inWords, withNumbers]);
    expect(mathProblems('demo/lesson', section)).toEqual([]);
  });

  test('a step without "With numbers." fails and says so', () => {
    expect(mathProblems('demo/lesson', step([origin, formula, inWords]))).toEqual([
      'demo/lesson › 1. A step: no "With numbers." paragraph after the last formula',
    ]);
  });

  test('"With numbers." before the last formula does not count', () => {
    const section = step([origin, formula, inWords, withNumbers, '$$\nd = 2c\n$$']);
    expect(mathProblems('demo/lesson', section)).toEqual([
      'demo/lesson › 1. A step: no in-words block after the last formula',
      'demo/lesson › 1. A step: no "With numbers." paragraph after the last formula',
    ]);
  });

  test('a step without the origin marker fails and says so', () => {
    expect(mathProblems('demo/lesson', step([formula, inWords, withNumbers]))).toEqual([
      'demo/lesson › 1. A step: no "Where it comes from." or "Why it has this shape." before the first formula',
    ]);
  });

  test('an origin marker after the first formula does not count', () => {
    expect(mathProblems('demo/lesson', step([formula, '', origin, '', inWords, withNumbers]))).toEqual([
      'demo/lesson › 1. A step: no "Where it comes from." or "Why it has this shape." before the first formula',
    ]);
  });

  test('the origin marker must start a paragraph', () => {
    const inSentence = 'We add the numbers, as in **Where it comes from.** above.';
    expect(mathProblems('demo/lesson', step([inSentence, '', formula, inWords, withNumbers]))).toEqual([
      'demo/lesson › 1. A step: no "Where it comes from." or "Why it has this shape." before the first formula',
    ]);
    const inList = '1. **Where it comes from.** We add the two numbers.';
    expect(mathProblems('demo/lesson', step([inList, '', formula, inWords, withNumbers]))).toEqual([
      'demo/lesson › 1. A step: no "Where it comes from." or "Why it has this shape." before the first formula',
    ]);
    expect(mathProblems('demo/lesson', step(['Some words first.', '', origin, '', formula, inWords, withNumbers]))).toEqual([]);
  });

  test('"Why it has this shape." is accepted as the origin marker', () => {
    const shape = '**Why it has this shape.** The sum grows with each part.';
    expect(mathProblems('demo/lesson', step([shape, formula, inWords, withNumbers]))).toEqual([]);
  });

  test('an e-notation number fails, unless it is inside code', () => {
    expect(mathProblems('demo/lesson', step([origin, formula, inWords, '**With numbers.** A step of 1e-4.']))).toEqual([
      'demo/lesson: the section shows the e-notation number "1e-4…"',
    ]);
    expect(mathProblems('demo/lesson', step([origin, formula, inWords, '**With numbers.** `gap=1e-6` is small.']))).toEqual([]);
  });

  test('an e-notation number with the Unicode minus fails too', () => {
    expect(mathProblems('demo/lesson', step([origin, formula, inWords, '**With numbers.** A step of 1e−4.']))).toEqual([
      'demo/lesson: the section shows the e-notation number "1e−4…"',
    ]);
  });

  test('the words NaN and Infinity fail', () => {
    expect(mathProblems('demo/lesson', step([origin, formula, inWords, withNumbers, 'It gives NaN.']))).toEqual([
      'demo/lesson: the section contains the word "NaN"',
    ]);
  });

  test('nan, infinity and inf fail in any letter case, also inside code', () => {
    for (const [text, word] of [['It gives nan.', 'nan'], ['It grows to infinity.', 'infinity'], ['It is INF.', 'INF'],
      ['The code prints `inf`.', 'inf'], ['The code prints `[nan 1.]`.', 'nan']]) {
      expect(mathProblems('demo/lesson', step([origin, formula, inWords, withNumbers, text]))).toEqual([
        `demo/lesson: the section contains the word "${word}"`,
      ]);
    }
  });

  test('words that only contain those letters pass', () => {
    const words = 'Information about an infinite line, from Nancy. KaTeX writes $\\infty$.';
    expect(mathProblems('demo/lesson', step([origin, formula, inWords, withNumbers, words]))).toEqual([]);
  });

  test('a step without a displayed formula needs no markers', () => {
    expect(mathProblems('demo/lesson', step(['A table and some text, with $x$ inline.']))).toEqual([]);
  });

  test('the section ends at the next "## " heading', () => {
    const text = ['# Title', '', step([origin, formula, inWords, withNumbers]), '## Settings that matter', '', '$$\nx\n$$'].join('\n');
    expect(mathProblems('demo/lesson', mathSection(text)!)).toEqual([]);
  });
});

describe('math sections of the lessons', () => {
  test('NOT_YET only names lessons that exist and have a math section', () => {
    const known = withMath.map((lesson) => lesson.slug);
    expect(NOT_YET.filter((slug) => !known.includes(slug))).toEqual([]);
    expect(new Set(NOT_YET).size).toBe(NOT_YET.length);
  });

  test('every lesson with a math section is either converted or on the list', () => {
    expect(withMath).toHaveLength(40);
    expect(converted.length + NOT_YET.length).toBe(withMath.length);
    console.log(`math sections converted: ${converted.length} of ${withMath.length}`);
  });

  for (const { slug, section } of converted) {
    test(`${slug}: every formula has its origin, its words and its numbers`, () => {
      expect(mathProblems(slug, section!)).toEqual([]);
    });
  }
});
