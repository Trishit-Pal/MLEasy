import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { SYMBOL_KEY, extractLessonFormulas, type LessonSource } from '../../src/data/formulas';
import { SECTIONS, allTopics } from '../../src/data/sections';

describe('formulas quick-reference extractor', () => {
  it('renders every SYMBOL_KEY entry cleanly with valid lesson links and zero katex errors', () => {
    const validSlugs = new Set(allTopics().map((t) => t.slug));
    expect(SYMBOL_KEY.length).toBeGreaterThanOrEqual(20);
    for (const sym of SYMBOL_KEY) {
      expect(validSlugs.has(sym.lessonSlug), `unknown lessonSlug: ${sym.lessonSlug}`).toBe(true);
      expect(sym.symbolHtml).toContain('katex');
      expect(sym.symbolHtml).not.toContain('katex-error');
    }
  });

  it('extracts displayed formulas from all 59 math sections with zero katex errors', () => {
    const root = join(process.cwd(), 'src', 'content', 'topics');
    const sources: LessonSource[] = [];
    for (const section of SECTIONS) {
      for (const topic of section.topics) {
        const body = readFileSync(join(root, `${topic.slug}.mdx`), 'utf8');
        sources.push({
          slug: topic.slug,
          title: topic.title,
          sectionId: section.id,
          sectionTitle: section.title,
          body,
        });
      }
    }

    const cards = extractLessonFormulas(sources);
    const coveredLessons = new Set(cards.map((c) => c.lessonSlug));
    expect(coveredLessons.size).toBeGreaterThanOrEqual(55);
    expect(cards.length).toBeGreaterThan(100);

    const ids = new Set(cards.map((c) => c.id));
    expect(ids.size).toBe(cards.length);

    for (const card of cards) {
      expect(card.stepAnchor.length).toBeGreaterThan(0);
      expect(card.formulasHtml.length).toBeGreaterThan(0);
      for (const html of card.formulasHtml) {
        expect(html).toContain('katex');
        expect(html, `katex-error in ${card.lessonSlug} / ${card.stepHeading}`).not.toContain('katex-error');
      }
    }
  });
});
