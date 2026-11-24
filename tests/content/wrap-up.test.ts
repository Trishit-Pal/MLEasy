// The texts of the Wrap-up lessons: wording that taught the wrong thing must not come back.
import { readFileSync } from 'node:fs';
import { describe, expect, test } from 'vitest';

const lesson = (path: string) => readFileSync(`src/content/topics/${path}.mdx`, 'utf8').replace(/\r\n/g, '\n').replace(/\s+/g, ' ');

describe('Which algorithm when?: models are chosen with validation data, the test data is used once at the end', () => {
  const text = lesson('wrap-up/which-algorithm-when');

  test('the baseline and the models are not compared on the test data', () => {
    expect(text).not.toMatch(/score on the test data/);
    expect(text).not.toMatch(/better on the test data/);
    expect(text).not.toMatch(/Measure it on the test data/);
    expect(text).not.toMatch(/On the test houses/);
    expect(text).not.toMatch(/let the test decide/);
    expect(text).toContain('On the validation houses');
  });

  test('"validation data" is explained where it is first used', () => {
    const body = text.slice(text.indexOf('---', 3)); // after the frontmatter, where Term works
    const firstUse = body.indexOf('validation data');
    expect(body.slice(firstUse - 30, firstUse)).toContain('<Term id="validation-data">');
  });
});
