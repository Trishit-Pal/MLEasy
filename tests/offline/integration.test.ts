import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { afterEach, expect, test, vi } from 'vitest';
import { offline, pruneLegacyKatexFonts, writeCrawlerFiles } from '../../src/offline/integration';

let root = '';
afterEach(() => {
  delete process.env.VERCEL;
  if (root) rmSync(root, { recursive: true, force: true });
});

test('after a build, sw.js lists every file of the build folder except its own sw.js, _headers and 404.html', () => {
  root = mkdtempSync(join(tmpdir(), 'mleasy-build-'));
  mkdirSync(join(root, 'a'));
  for (const file of ['index.html', '_headers', '404.html', 'sw.js', 'a/index.html', 'a/sw.js']) writeFileSync(join(root, file), file);

  const hook = offline().hooks['astro:build:done'] as unknown as (options: { dir: URL; logger: { info: () => void } }) => void;
  hook({ dir: pathToFileURL(root + '/'), logger: { info: vi.fn() } });

  const text = readFileSync(join(root, 'sw.js'), 'utf8');
  // only the sw.js at the top is the worker; a file of that name in a sub-folder is part of the site
  expect(JSON.parse(/const URLS = (\[[\s\S]*?\]);/.exec(text)![1])).toEqual(['/', '/a/', '/a/sw.js']);
  expect(existsSync(join(root, '_headers'))).toBe(true);
});

test('pruneLegacyKatexFonts removes redundant woff/ttf fallbacks, preserves Size3 woff when no woff2 exists, and cleans CSS', () => {
  root = mkdtempSync(join(tmpdir(), 'mleasy-fonts-'));
  const astroDir = join(root, '_astro');
  mkdirSync(astroDir);
  for (const f of [
    'KaTeX_Main-Regular.aaa.woff2',
    'KaTeX_Main-Regular.bbb.woff',
    'KaTeX_Main-Regular.ccc.ttf',
    'KaTeX_Size3-Regular.ddd.woff',
    'KaTeX_Size3-Regular.eee.ttf',
  ]) {
    writeFileSync(join(astroDir, f), f);
  }
  const cssPath = join(astroDir, 'Base.css');
  writeFileSync(
    cssPath,
    '@font-face{font-family:KaTeX_Main;src:url(/_astro/KaTeX_Main-Regular.aaa.woff2)format("woff2"),url(/_astro/KaTeX_Main-Regular.bbb.woff)format("woff"),url(/_astro/KaTeX_Main-Regular.ccc.ttf)format("truetype")}' +
      '@font-face{font-family:KaTeX_Size3;src:url(/_astro/KaTeX_Size3-Regular.ddd.woff)format("woff"),url(/_astro/KaTeX_Size3-Regular.eee.ttf)format("truetype")}',
  );

  expect(pruneLegacyKatexFonts(root)).toBe(3);
  expect(existsSync(join(astroDir, 'KaTeX_Main-Regular.aaa.woff2'))).toBe(true);
  expect(existsSync(join(astroDir, 'KaTeX_Main-Regular.bbb.woff'))).toBe(false);
  expect(existsSync(join(astroDir, 'KaTeX_Main-Regular.ccc.ttf'))).toBe(false);
  expect(existsSync(join(astroDir, 'KaTeX_Size3-Regular.ddd.woff'))).toBe(true);
  expect(existsSync(join(astroDir, 'KaTeX_Size3-Regular.eee.ttf'))).toBe(false);

  const css = readFileSync(cssPath, 'utf8');
  expect(css).toContain('KaTeX_Main-Regular.aaa.woff2');
  expect(css).not.toContain('KaTeX_Main-Regular.bbb.woff');
  expect(css).not.toContain('KaTeX_Main-Regular.ccc.ttf');
  expect(css).toContain('KaTeX_Size3-Regular.ddd.woff');
  expect(css).not.toContain('KaTeX_Size3-Regular.eee.ttf');
});

test('on Vercel builds (VERCEL=1), dist/_headers is removed so it is not served publicly', () => {
  process.env.VERCEL = '1';
  root = mkdtempSync(join(tmpdir(), 'mleasy-vercel-'));
  for (const file of ['index.html', '_headers']) writeFileSync(join(root, file), file);

  const hook = offline().hooks['astro:build:done'] as unknown as (options: { dir: URL; logger: { info: () => void } }) => void;
  hook({ dir: pathToFileURL(root + '/'), logger: { info: vi.fn() } });

  expect(existsSync(join(root, '_headers'))).toBe(false);
});

test('writeCrawlerFiles emits robots.txt always and sitemap.xml when a site URL is configured', () => {
  root = mkdtempSync(join(tmpdir(), 'mleasy-seo-'));
  writeCrawlerFiles(root, ['/', '/sources/', '/_astro/app.js']);
  expect(readFileSync(join(root, 'robots.txt'), 'utf8')).toBe('User-agent: *\nAllow: /\n');
  expect(existsSync(join(root, 'sitemap.xml'))).toBe(false);

  writeCrawlerFiles(root, ['/', '/sources/', '/_astro/app.js'], 'https://mleasy.example.com/');
  expect(readFileSync(join(root, 'robots.txt'), 'utf8')).toContain('Sitemap: https://mleasy.example.com/sitemap.xml');
  const sitemap = readFileSync(join(root, 'sitemap.xml'), 'utf8');
  expect(sitemap).toContain('<loc>https://mleasy.example.com/</loc>');
  expect(sitemap).toContain('<loc>https://mleasy.example.com/sources/</loc>');
  expect(sitemap).not.toContain('/_astro/app.js');
});
