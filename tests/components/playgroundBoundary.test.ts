import { readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';

const SRC_DIR = join(process.cwd(), 'src');
const PLAYGROUNDS_DIR = join(SRC_DIR, 'playgrounds');

function walkFiles(dir: string, exts: string[]): string[] {
  const results: string[] = [];
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const full = join(dir, entry.name);
    if (entry.isDirectory()) results.push(...walkFiles(full, exts));
    else if (exts.some((ext) => entry.name.endsWith(ext))) results.push(full);
  }
  return results;
}

describe('playground island error boundary guard', () => {
  it('wraps every exported *Playground component with withPlaygroundBoundary at the island root', () => {
    const files = readdirSync(PLAYGROUNDS_DIR)
      .filter((file) => file.endsWith('Playground.tsx'))
      .sort();

    expect(files.length).toBeGreaterThanOrEqual(60);

    const unwrapped: string[] = [];
    for (const file of files) {
      const name = file.replace(/\.tsx$/, '');
      const source = readFileSync(join(PLAYGROUNDS_DIR, file), 'utf8');
      const expectedExport = new RegExp(
        `export\\s+const\\s+${name}\\s*=\\s*withPlaygroundBoundary\\(\\s*${name}View\\b`,
      );
      if (!expectedExport.test(source)) {
        unwrapped.push(file);
      }
    }

    expect(unwrapped).toEqual([]);
  });

  it('covers 100% of client:* React islands across all .astro and .mdx files with an error boundary', () => {
    const quizSource = readFileSync(join(SRC_DIR, 'components', 'Quiz.tsx'), 'utf8');
    expect(quizSource).toContain('<PlaygroundErrorBoundary');
    const quizReviewSource = readFileSync(join(SRC_DIR, 'components', 'QuizReview.tsx'), 'utf8');
    expect(quizReviewSource).toContain('<PlaygroundErrorBoundary');
    const methodFinderSource = readFileSync(join(SRC_DIR, 'components', 'MethodFinder.tsx'), 'utf8');
    expect(methodFinderSource).toContain('<PlaygroundErrorBoundary');

    const wrappedNames = new Set(
      readdirSync(PLAYGROUNDS_DIR)
        .filter((f) => f.endsWith('Playground.tsx'))
        .map((f) => f.replace(/\.tsx$/, '')),
    );
    wrappedNames.add('Quiz');
    wrappedNames.add('QuizReview');
    wrappedNames.add('MethodFinder');

    const uncovered: string[] = [];
    for (const file of walkFiles(SRC_DIR, ['.astro', '.mdx'])) {
      const text = readFileSync(file, 'utf8');
      for (const match of text.matchAll(/<([A-Z][A-Za-z0-9]*)[^>]*\bclient:[a-z]+/g)) {
        if (!wrappedNames.has(match[1])) uncovered.push(`${file}: <${match[1]} />`);
      }
    }

    expect(uncovered).toEqual([]);
  });
});
