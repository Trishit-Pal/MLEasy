import { readFileSync } from 'node:fs';
import { expect, test } from 'vitest';

// A host must never answer /sw.js from its own cache, or learners would keep an old worker (and an old site).
test('public/_headers tells the host not to cache /sw.js, sets clickjacking headers, and caches /_astro/* immutably', () => {
  const text = readFileSync('public/_headers', 'utf8').replace(/\r\n/g, '\n');
  expect(text).toMatch(/^\/sw\.js\n[ \t]+Cache-Control: no-cache\n[ \t]+Content-Type: application\/javascript; charset=utf-8$/m);
  expect(text).toMatch(/^\/\*[\s\S]*?X-Frame-Options: DENY/m);
  expect(text).toMatch(/^\/\*[\s\S]*?Content-Security-Policy: frame-ancestors 'none'$/m);
  expect(text).not.toMatch(/script-src/);
  expect(text).toMatch(/^\/_astro\/\*\n[ \t]+Cache-Control: public, max-age=31536000, immutable$/m);
});

test('vercel.json configures trailingSlash, clickjacking headers, immutable /_astro/* caching, and /sw.js freshness', () => {
  const config = JSON.parse(readFileSync('vercel.json', 'utf8')) as {
    trailingSlash?: boolean;
    headers: { source: string; headers: { key: string; value: string }[] }[];
  };
  expect(config.trailingSlash).toBe(true);

  const root = config.headers.find((h) => h.source === '/(.*)');
  expect(root?.headers).toContainEqual({ key: 'X-Frame-Options', value: 'DENY' });
  expect(root?.headers).toContainEqual({ key: 'Content-Security-Policy', value: "frame-ancestors 'none'" });
  expect(root?.headers.some((h) => h.value.includes('script-src'))).toBe(false);

  const astroAssets = config.headers.find((h) => h.source === '/_astro/(.*)');
  expect(astroAssets?.headers).toContainEqual({ key: 'Cache-Control', value: 'public, max-age=31536000, immutable' });

  const sw = config.headers.find((h) => h.source === '/sw.js');
  expect(sw?.headers).toContainEqual({ key: 'Cache-Control', value: 'no-cache' });
  expect(sw?.headers).toContainEqual({ key: 'Content-Type', value: 'application/javascript; charset=utf-8' });
});

test('astro.config.mjs pins trailingSlash to always and package.json pins Node >= 20.12', () => {
  const astroConfig = readFileSync('astro.config.mjs', 'utf8');
  expect(astroConfig).toMatch(/trailingSlash:\s*'always'/);

  const pkg = JSON.parse(readFileSync('package.json', 'utf8')) as { engines?: { node?: string } };
  expect(pkg.engines?.node).toBe('>=20.12');
});
