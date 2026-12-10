import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { SYMBOL_KEY, extractLessonFormulas, renderTexHtml, texToPlainText, type LessonSource } from '../../src/data/formulas';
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

  it('fails fast on malformed TeX and converts inline TeX macros to readable plain text', () => {
    expect(() => renderTexHtml('\\notARealMacroEver{1}', false)).toThrow();
    expect(texToPlainText('1 - 2\\alpha')).toBe('1 - 2α');
    expect(texToPlainText('\\binom{n}{k}')).toBe('C(n, k)');
    expect(texToPlainText('\\text{Var}(X + Y)')).toBe('Var(X + Y)');
  });

  it('extracts displayed formulas and inline-math "In words" from all 59 math sections with zero raw LaTeX leaks', () => {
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

    let inlineMathCards = 0;
    for (const card of cards) {
      expect(card.stepAnchor.length).toBeGreaterThan(0);
      expect(card.formulasHtml.length).toBeGreaterThan(0);
      for (const html of card.formulasHtml) {
        expect(html).toContain('katex');
        expect(html, `katex-error in ${card.lessonSlug} / ${card.stepHeading}`).not.toContain('katex-error');
      }
      expect(card.inWords, `raw TeX backslash in ${card.id}: ${card.inWords}`).not.toMatch(/\\[a-zA-Z]+/);
      expect(card.inWordsHtml, `katex-error in inWordsHtml of ${card.id}`).not.toContain('katex-error');
      if (card.inWordsHtml.includes('class="katex"')) inlineMathCards += 1;
    }
    expect(inlineMathCards).toBeGreaterThanOrEqual(35);
  });
});
