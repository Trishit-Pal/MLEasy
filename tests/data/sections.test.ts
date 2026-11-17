import { describe, expect, test } from 'vitest';
import { SECTIONS, allTopics } from '../../src/data/sections';

describe('site map', () => {
  test('has the 9 sections in teaching order', () => {
    expect(SECTIONS.map((s) => s.id)).toEqual([
      'starter', 'core', 'optimization', 'regression', 'classification',
      'trees', 'unsupervised', 'neural', 'wrap-up',
    ]);
  });

  test('lists all 42 topics', () => {
    expect(allTopics()).toHaveLength(42);
  });

  test('gives every topic a unique slug', () => {
    const slugs = allTopics().map((t) => t.slug);
    expect(new Set(slugs).size).toBe(slugs.length);
  });

  test('uses section/topic slugs made of lowercase letters, digits and dashes', () => {
    for (const t of allTopics()) expect(t.slug).toMatch(/^[a-z0-9-]+\/[a-z0-9-]+$/);
  });

  test('tags each topic with the section that holds it', () => {
    const linear = allTopics().find((t) => t.slug === 'regression/linear-regression');
    expect(linear?.sectionId).toBe('regression');
  });
});
