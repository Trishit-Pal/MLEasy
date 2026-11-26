import { describe, expect, test } from 'vitest';
import { TICKS_KEY, parseTicks } from '../../src/data/checklistTicks';

const known = new Set(['a', 'b']);

describe('parseTicks', () => {
  test('uses one fixed storage key', () => {
    expect(TICKS_KEY).toBe('mleasy-checklist');
  });

  test('gives an empty list when nothing is stored', () => {
    expect(parseTicks(null, known)).toEqual([]);
  });

  test('gives an empty list for text that is not JSON', () => {
    expect(parseTicks('not json', known)).toEqual([]);
  });

  test('gives an empty list for JSON that is not a list', () => {
    expect(parseTicks('{"a":1}', known)).toEqual([]);
    expect(parseTicks('"a"', known)).toEqual([]);
  });

  test('keeps only known ids, each once, in stored order', () => {
    expect(parseTicks('["a","zzz",3,"a","b"]', known)).toEqual(['a', 'b']);
    expect(parseTicks('["b","a"]', known)).toEqual(['b', 'a']);
  });

  test('gives an empty list for an empty list', () => {
    expect(parseTicks('[]', known)).toEqual([]);
  });
});
