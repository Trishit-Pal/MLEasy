import { describe, expect, it } from 'vitest';
import { METHOD_ENTRIES, METHOD_GOALS, rankMethods } from '../../src/data/methodFinderData';
import { allTopics } from '../../src/data/sections';

describe('MethodFinder data', () => {
  const validSlugs = new Set(allTopics().map((t) => t.slug));

  it('links every method entry to a real lesson slug', () => {
    const bad = METHOD_ENTRIES.filter((entry) => !validSlugs.has(entry.slug)).map((e) => e.slug);
    expect(bad).toEqual([]);
  });

  it('returns at least one method for every selectable goal', () => {
    for (const goal of METHOD_GOALS) {
      const ranked = rankMethods(goal.id, new Set());
      expect(ranked.length, `goal ${goal.id} has no matches`).toBeGreaterThan(0);
    }
  });

  it('ranks methods matching more constraints ahead of weaker matches', () => {
    const ranked = rankMethods('predict-category', new Set(['rare-events', 'interpretable']));
    expect(ranked[0].matchedTags.length).toBe(2);
    for (let i = 1; i < ranked.length; i++) {
      expect(ranked[i - 1].matchedTags.length).toBeGreaterThanOrEqual(ranked[i].matchedTags.length);
    }
  });
});
