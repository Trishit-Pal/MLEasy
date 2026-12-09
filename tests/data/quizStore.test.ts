import { describe, expect, it } from 'vitest';
import { parseQuizStore } from '../../src/data/quizStore';

describe('quizStore', () => {
  const valid = new Set(['regression/linear-regression', 'advanced/information-theory']);

  it('returns empty store on null, corrupt JSON, or non-object values', () => {
    expect(parseQuizStore(null, valid)).toEqual({});
    expect(parseQuizStore('{bad json', valid)).toEqual({});
    expect(parseQuizStore('[]', valid)).toEqual({});
    expect(parseQuizStore('"hello"', valid)).toEqual({});
  });

  it('drops unknown slugs, out-of-range missed indexes, and invalid scores while keeping valid records', () => {
    const raw = JSON.stringify({
      'regression/linear-regression': { right: 3, total: 5, missed: [4, 1, 1, 99, -1] },
      'unknown/slug': { right: 5, total: 5, missed: [] },
      'advanced/information-theory': { right: 7, total: 5, missed: [] },
    });
    expect(parseQuizStore(raw, valid)).toEqual({
      'regression/linear-regression': { right: 3, total: 5, missed: [1, 4] },
    });
  });
});
