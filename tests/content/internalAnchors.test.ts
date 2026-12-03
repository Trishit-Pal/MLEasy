import { readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';

const TOPICS_DIR = join(process.cwd(), 'src', 'content', 'topics');

/** Matches GitHub / Astro heading slugification for ASCII + math headings. */
function slugifyHeading(text: string): string {
  return text
    .trim()
    .toLowerCase()
    .replace(/[`*_~]/g, '')
    .replace(/[^\p{L}\p{N}\s-]/gu, '')
    .replace(/\s/g, '-');
}

function loadLessons(): Map<string, string> {
  const lessons = new Map<string, string>();
  for (const section of readdirSync(TOPICS_DIR, { withFileTypes: true })) {
    if (!section.isDirectory()) continue;
    for (const file of readdirSync(join(TOPICS_DIR, section.name))) {
      if (!file.endsWith('.mdx')) continue;
      const slug = `${section.name}/${file.replace(/\.mdx$/, '')}`;
      lessons.set(slug, readFileSync(join(TOPICS_DIR, section.name, file), 'utf8'));
    }
  }
  return lessons;
}

function headingIdsOf(mdx: string): Set<string> {
  const ids = new Set<string>(['summary', 'quiz', 'sources']);
  const counts = new Map<string, number>();
  for (const line of mdx.split(/\r?\n/)) {
    const match = line.match(/^#{2,6}\s+(.+)$/);
    if (!match) continue;
    const base = slugifyHeading(match[1]);
    const seen = counts.get(base) ?? 0;
    counts.set(base, seen + 1);
    ids.add(seen === 0 ? base : `${base}-${seen}`);
  }
  return ids;
}

describe('internal topic anchor links', () => {
  it('resolves every /topics/<slug>/#<anchor> link across all lessons to a real heading', () => {
    const lessons = loadLessons();
    expect(lessons.size).toBeGreaterThanOrEqual(47);

    const headingsBySlug = new Map<string, Set<string>>();
    for (const [slug, mdx] of lessons) {
      headingsBySlug.set(slug, headingIdsOf(mdx));
    }

    const broken: string[] = [];
    for (const [fromSlug, mdx] of lessons) {
      for (const match of mdx.matchAll(/\]\(\/topics\/([^)#]+?)\/#([^)]+)\)/g)) {
        const targetSlug = match[1];
        const anchor = match[2];
        const ids = headingsBySlug.get(targetSlug);
        if (!ids || !ids.has(anchor)) {
          broken.push(`${fromSlug} -> /topics/${targetSlug}/#${anchor}`);
        }
      }
    }

    expect(broken).toEqual([]);
  });
});
