import { readFileSync } from 'node:fs';
import { expect, test } from 'vitest';

// A host must never answer /sw.js from its own cache, or learners would keep an old worker (and an old site).
test('public/_headers tells the host not to cache /sw.js, sets security headers, and configures CDN cache rules', () => {
  const text = readFileSync('public/_headers', 'utf8').replace(/\r\n/g, '\n');
  expect(text).toMatch(/^\/sw\.js\n[ \t]+Cache-Control: no-cache\n[ \t]+Content-Type: application\/javascript; charset=utf-8$/m);
  expect(text).toMatch(/^\/\*[\s\S]*?X-Frame-Options: DENY/m);
  expect(text).toMatch(/^\/\*[\s\S]*?Content-Security-Policy: frame-ancestors 'none'$/m);
  expect(text).toMatch(/^\/\*[\s\S]*?Strict-Transport-Security: max-age=31536000; includeSubDomains$/m);
  expect(text).toMatch(/^\/\*[\s\S]*?Cross-Origin-Opener-Policy: same-origin$/m);
  expect(text).toMatch(/^\/\*[\s\S]*?Cross-Origin-Resource-Policy: same-origin$/m);
  expect(text).not.toMatch(/script-src/);
  expect(text).toMatch(/^\/_astro\/\*\n[ \t]+Cache-Control: public, max-age=31536000, immutable$/m);
  expect(text).toMatch(/^\/downloads\/\*\n[ \t]+Cache-Control: public, max-age=86400, stale-while-revalidate=604800$/m);
  expect(text).toMatch(/^\/search-index\.json\n[ \t]+Cache-Control: public, max-age=0, s-maxage=3600, stale-while-revalidate=86400$/m);
  expect(text).toMatch(/^\/robots\.txt\n[ \t]+Cache-Control: public, max-age=3600, stale-while-revalidate=86400$/m);
  expect(text).toMatch(/^\/sitemap\.xml\n[ \t]+Cache-Control: public, max-age=3600, stale-while-revalidate=86400$/m);
  expect(text).toMatch(/^\/\.well-known\/security\.txt\n[ \t]+Cache-Control: public, max-age=3600, stale-while-revalidate=86400\n[ \t]+Content-Type: text\/plain; charset=utf-8$/m);
});

test('vercel.json configures trailingSlash, security headers, CDN cache rules, and /sw.js freshness without routes conflict', () => {
  const config = JSON.parse(readFileSync('vercel.json', 'utf8')) as {
    trailingSlash?: boolean;
    routes?: unknown;
    headers: { source: string; headers: { key: string; value: string }[] }[];
  };
  expect(config.trailingSlash).toBe(true);
  expect(config.routes).toBeUndefined();

  const root = config.headers.find((h) => h.source === '/(.*)');
  expect(root?.headers).toContainEqual({ key: 'X-Frame-Options', value: 'DENY' });
  expect(root?.headers).toContainEqual({ key: 'Content-Security-Policy', value: "frame-ancestors 'none'" });
  expect(root?.headers).toContainEqual({ key: 'Strict-Transport-Security', value: 'max-age=31536000; includeSubDomains' });
  expect(root?.headers).toContainEqual({ key: 'Cross-Origin-Opener-Policy', value: 'same-origin' });
  expect(root?.headers).toContainEqual({ key: 'Cross-Origin-Resource-Policy', value: 'same-origin' });
  expect(root?.headers.some((h) => h.value.includes('script-src'))).toBe(false);

  const astroAssets = config.headers.find((h) => h.source === '/_astro/(.*)');
  expect(astroAssets?.headers).toContainEqual({ key: 'Cache-Control', value: 'public, max-age=31536000, immutable' });

  const downloads = config.headers.find((h) => h.source === '/downloads/(.*)');
  expect(downloads?.headers).toContainEqual({ key: 'Cache-Control', value: 'public, max-age=86400, stale-while-revalidate=604800' });

  const searchIndex = config.headers.find((h) => h.source === '/search-index.json');
  expect(searchIndex?.headers).toContainEqual({ key: 'Cache-Control', value: 'public, max-age=0, s-maxage=3600, stale-while-revalidate=86400' });

  const robots = config.headers.find((h) => h.source === '/robots.txt');
  expect(robots?.headers).toContainEqual({ key: 'Cache-Control', value: 'public, max-age=3600, stale-while-revalidate=86400' });

  const sitemap = config.headers.find((h) => h.source === '/sitemap.xml');
  expect(sitemap?.headers).toContainEqual({ key: 'Cache-Control', value: 'public, max-age=3600, stale-while-revalidate=86400' });

  const securityTxt = config.headers.find((h) => h.source === '/.well-known/security.txt');
  expect(securityTxt?.headers).toContainEqual({ key: 'Cache-Control', value: 'public, max-age=3600, stale-while-revalidate=86400' });
  expect(securityTxt?.headers).toContainEqual({ key: 'Content-Type', value: 'text/plain; charset=utf-8' });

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
