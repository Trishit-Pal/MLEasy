import { readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { GLOSSARY } from '../../src/data/glossary';
import { allTopics } from '../../src/data/sections';
import { collectGlossaryUsage, extractTermIds } from '../../src/data/glossaryUsage';

describe('glossaryUsage', () => {
  it('extracts deduplicated Term ids in order of appearance', () => {
    const mdx = 'First <Term id="overfitting">overfit</Term>, then <Term id=\'loss\'>loss</Term>, again <Term id="overfitting">overfit</Term>.';
    expect(extractTermIds(mdx)).toEqual(['overfitting', 'loss']);
  });

  it('maps real lesson Term tags back to valid glossary ids in curriculum order', () => {
    const root = join(process.cwd(), 'src', 'content', 'topics');
    const lessons = allTopics().map((topic) => ({
      slug: topic.slug,
      title: topic.title,
      body: readFileSync(join(root, `${topic.slug}.mdx`), 'utf8'),
    }));
    expect(readdirSync(root).length).toBeGreaterThan(0);

    const usage = collectGlossaryUsage(lessons);
    const usedIds = Object.keys(usage);
    expect(usedIds.length).toBeGreaterThan(50);

    for (const id of usedIds) {
      expect(GLOSSARY[id], `unknown glossary id "${id}" used in MDX`).toBeDefined();
      const refs = usage[id]!;
      expect(refs.length).toBeGreaterThan(0);
      expect(new Set(refs.map((r) => r.slug)).size).toBe(refs.length);
    }
  });
});
