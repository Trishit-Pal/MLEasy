import { describe, expect, test } from 'vitest';
import { SECTIONS, allTopics, comparedSections, comparedTopics, type Section } from '../../src/data/sections';

describe('site map', () => {
  test('has the 13 sections in teaching order', () => {
    expect(SECTIONS.map((s) => s.id)).toEqual([
      'starter', 'core', 'optimization', 'regression', 'classification',
      'trees', 'unsupervised', 'neural', 'wrap-up', 'probability', 'inference', 'experiments', 'advanced',
    ]);
  });

  test('lists all 61 topics', () => {
    expect(allTopics()).toHaveLength(61);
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

describe('the comparison pages', () => {
  const sample: Section[] = [
    { id: 'a', title: 'A', topics: [{ slug: 'a/one', title: 'One' }], compare: true },
    { id: 'b', title: 'B', topics: [{ slug: 'b/two', title: 'Two' }], compare: false },
    { id: 'c', title: 'C', topics: [{ slug: 'c/three', title: 'Three' }], compare: true },
  ];

  test('comparedSections leaves out a section with compare: false and keeps the order', () => {
    expect(comparedSections(sample).map((s) => s.id)).toEqual(['a', 'c']);
  });

  test('comparedTopics returns only the topics of the compared sections, tagged with their section', () => {
    expect(comparedTopics(sample)).toEqual([
      { slug: 'a/one', title: 'One', sectionId: 'a' },
      { slug: 'c/three', title: 'Three', sectionId: 'c' },
    ]);
  });

  test('the 9 machine learning sections are compared; the 4 statistics and advanced sections are not', () => {
    expect(comparedSections().map((s) => s.id)).toEqual(
      SECTIONS.map((s) => s.id).filter(
        (id) => id !== 'probability' && id !== 'inference' && id !== 'experiments' && id !== 'advanced',
      ),
    );
    expect(comparedTopics()).toHaveLength(42);
    expect(
      comparedTopics().some(
        (t) =>
          t.slug.startsWith('probability/') ||
          t.slug.startsWith('inference/') ||
          t.slug.startsWith('experiments/') ||
          t.slug.startsWith('advanced/'),
      ),
    ).toBe(false);
  });
});
