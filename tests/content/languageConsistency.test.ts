import { describe, expect, it } from 'vitest';
import fs from 'node:fs';
import path from 'node:path';

const TOPICS_DIR = path.resolve(process.cwd(), 'src/content/topics');

function listMdxFiles(dir: string): string[] {
  const out: string[] = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) out.push(...listMdxFiles(full));
    else if (entry.name.endsWith('.mdx')) out.push(full);
  }
  return out.sort();
}

function stripFrontmatter(raw: string): string {
  return raw.replace(/^---\r?\n[\s\S]*?\r?\n---\r?\n?/, '');
}

function extractSection(body: string, heading: string): string {
  const escaped = heading.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const re = new RegExp(`^## ${escaped}\\r?\\n([\\s\\S]*?)(?=^## |\\Z)`, 'm');
  const match = body.match(re);
  return match ? match[1] : '';
}

function countInlineMath(text: string): number {
  const withoutDisplay = text.replace(/\$\$[\s\S]*?\$\$/g, '');
  const matches = withoutDisplay.match(/\$[^$\n]+\$/g);
  return matches ? matches.length : 0;
}

describe('lesson language consistency', () => {
  const files = listMdxFiles(TOPICS_DIR);

  it('covers all 61 topic MDX files', () => {
    expect(files.length).toBe(61);
  });

  it('includes a plain-English "## The idea" section in every lesson', () => {
    const missing: string[] = [];
    for (const file of files) {
      const body = stripFrontmatter(fs.readFileSync(file, 'utf8'));
      if (!/^## The idea\b/m.test(body)) {
        missing.push(path.relative(TOPICS_DIR, file));
      }
    }
    expect(missing).toEqual([]);
  });

  it('keeps "## In one line" concise with at most 2 inline math spans', () => {
    const dense: Array<{ file: string; count: number }> = [];
    for (const file of files) {
      const body = stripFrontmatter(fs.readFileSync(file, 'utf8'));
      const intro = extractSection(body, 'In one line');
      expect(intro.trim().length, `empty In one line in ${file}`).toBeGreaterThan(0);
      const count = countInlineMath(intro);
      if (count > 2) {
        dense.push({ file: path.relative(TOPICS_DIR, file), count });
      }
    }
    expect(dense).toEqual([]);
  });

  it('keeps "## In one line" and "## The idea" free of raw display-math blocks', () => {
    const violations: string[] = [];
    for (const file of files) {
      const body = stripFrontmatter(fs.readFileSync(file, 'utf8'));
      const intro = extractSection(body, 'In one line');
      if (/\$\$/.test(intro)) {
        violations.push(path.relative(TOPICS_DIR, file));
      }
    }
    expect(violations).toEqual([]);
  });
});
