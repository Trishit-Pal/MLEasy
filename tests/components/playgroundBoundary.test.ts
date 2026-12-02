import { readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';

const PLAYGROUNDS_DIR = join(process.cwd(), 'src', 'playgrounds');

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
});
