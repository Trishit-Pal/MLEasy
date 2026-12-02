import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { afterEach, expect, test, vi } from 'vitest';
import { offline } from '../../src/offline/integration';

let root = '';
afterEach(() => rmSync(root, { recursive: true, force: true }));

test('after a build, sw.js lists every file of the build folder except its own sw.js, _headers and 404.html', () => {
  root = mkdtempSync(join(tmpdir(), 'mleasy-build-'));
  mkdirSync(join(root, 'a'));
  for (const file of ['index.html', '_headers', '404.html', 'sw.js', 'a/index.html', 'a/sw.js']) writeFileSync(join(root, file), file);

  const hook = offline().hooks['astro:build:done'] as unknown as (options: { dir: URL; logger: { info: () => void } }) => void;
  hook({ dir: pathToFileURL(root + '/'), logger: { info: vi.fn() } });

  const text = readFileSync(join(root, 'sw.js'), 'utf8');
  // only the sw.js at the top is the worker; a file of that name in a sub-folder is part of the site
  expect(JSON.parse(/const URLS = (\[[\s\S]*?\]);/.exec(text)![1])).toEqual(['/', '/a/', '/a/sw.js']);
});
